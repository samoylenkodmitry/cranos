use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::{
    find_ascii_ci_pos, first_matching_line, intersect_sorted_u32_in_place,
    write_truncated_chars_into,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    InlinePostingLists, QueryTermsBuf, find_best_matching_line_terms, score_bm25_into,
};
use cranos_runtime::kernel_cranpose_clip_search_hotpath::select_top_k_ranked_in_place;

use super::store::{INDEX, IndexHit, RamSearchIndex};
use crate::cpu;

#[inline]
fn pack_trigram(a: u8, b: u8, c: u8) -> u32 {
    ((a as u32) << 16) | ((b as u32) << 8) | (c as u32)
}

fn find_best_line(text: &str, needle: &str, terms: &QueryTermsBuf) -> (usize, String) {
    let (line_no, best_text) = find_best_matching_line_terms(text, needle, terms);
    let mut snippet = String::with_capacity(best_text.len().min(180));
    write_truncated_chars_into(&mut snippet, best_text, 180);
    (line_no, snippet)
}

fn query_substr_locked(
    idx: &RamSearchIndex,
    needle: &str,
    lim: usize,
    t0: u64,
) -> (Vec<IndexHit>, u64) {
    enum SubCands<'a> {
        All,
        Borrowed(&'a [u32]),
        Owned(Vec<u32>),
    }
    let nb = needle.as_bytes();
    let mut candidates = SubCands::All;
    if nb.len() >= 3 {
        let mut lists = InlinePostingLists::new();
        for w in nb.windows(3) {
            if w[0] >= 0x20
                && w[1] >= 0x20
                && w[2] >= 0x20
                && w[0] < 0x7F
                && w[1] < 0x7F
                && w[2] < 0x7F
            {
                let key = pack_trigram(
                    w[0].to_ascii_lowercase(),
                    w[1].to_ascii_lowercase(),
                    w[2].to_ascii_lowercase(),
                );
                let Some(pl) = idx.trigrams.get(&key) else {
                    return (Vec::new(), cpu::now_nanos().saturating_sub(t0) / 1000);
                };
                lists.push(pl.as_slice());
            }
        }
        let sorted = lists.sort_and_as_slice();
        if let Some((&first, rest)) = sorted.split_first() {
            if rest.is_empty() {
                candidates = SubCands::Borrowed(first);
            } else {
                let mut acc = first.to_vec();
                for &pl in rest {
                    intersect_sorted_u32_in_place(&mut acc, pl);
                    if acc.is_empty() {
                        break;
                    }
                }
                candidates = SubCands::Owned(acc);
            }
        }
    }

    let mut hits = Vec::with_capacity(lim.min(16));
    let mut check_doc = |did: usize| -> bool {
        let doc = &idx.docs[did];
        if let Some((line, trimmed)) = first_matching_line(&doc.text, needle) {
            let mut snippet = String::with_capacity(trimmed.len().min(180));
            write_truncated_chars_into(&mut snippet, trimmed, 180);
            hits.push(IndexHit {
                path: doc.path.clone(),
                line,
                score: 1.0,
                snippet,
            });
            return hits.len() >= lim;
        }
        false
    };
    match candidates {
        SubCands::Borrowed(cands) => {
            for &did in cands {
                if check_doc(did as usize) {
                    break;
                }
            }
        }
        SubCands::Owned(cands) => {
            for did in cands {
                if check_doc(did as usize) {
                    break;
                }
            }
        }
        SubCands::All => {
            for did in 0..idx.docs.len() {
                if check_doc(did) {
                    break;
                }
            }
        }
    }
    (hits, cpu::now_nanos().saturating_sub(t0) / 1000)
}

/// Searches the RAM index using Okapi BM25 (`mode = "bm25"`) or trigram-accelerated
/// case-insensitive substring matching (`mode = "substr"`). Returns `(hits, query_us)`.
pub fn query(q: &str, mode: &str, limit: usize) -> Result<(Vec<IndexHit>, u64), String> {
    let t0 = cpu::now_nanos();
    let needle = q.trim();
    if needle.is_empty() {
        return Err(String::from("empty search query"));
    }
    let lim = limit.clamp(1, 50);
    let guard = INDEX.lock();
    let idx = guard.as_ref().ok_or_else(|| {
        String::from("index not built (call index_files or POST /search/index first)")
    })?;
    if idx.docs.is_empty() {
        return Ok((Vec::new(), cpu::now_nanos().saturating_sub(t0) / 1000));
    }

    if mode.eq_ignore_ascii_case("substr") || mode.eq_ignore_ascii_case("trigram") {
        return Ok(query_substr_locked(idx, needle, lim, t0));
    }

    // Okapi BM25 ranking (k1 = 1.2, b = 0.75) with exact-substring bonus.
    let qterms = QueryTermsBuf::tokenize(needle);
    if qterms.is_empty() {
        return Ok(query_substr_locked(idx, needle, lim, t0));
    }

    let n_docs = idx.docs.len() as f64;
    let avg_dl = (idx.total_tokens as f64 / n_docs).max(1.0);

    let mut tp_inline: [(f64, &[(u32, u16)]); 16] = [(0.0, &[]); 16];
    let mut tp_inline_len = 0usize;
    let mut tp_spill: Vec<(f64, &[(u32, u16)])> = Vec::new();
    qterms.for_each(|term| {
        if let Some(postings) = idx.terms.get(term) {
            let df = postings.len() as f64;
            let idf = libm::log((n_docs - df + 0.5) / (df + 0.5) + 1.0);
            let pair = (idf, postings.as_slice());
            if tp_spill.is_empty() && tp_inline_len < tp_inline.len() {
                tp_inline[tp_inline_len] = pair;
                tp_inline_len += 1;
            } else {
                if tp_spill.is_empty() {
                    tp_spill.reserve(tp_inline_len + 8);
                    tp_spill.extend_from_slice(&tp_inline[..tp_inline_len]);
                }
                tp_spill.push(pair);
            }
        }
    });
    let term_postings: &[(f64, &[(u32, u16)])] = if tp_spill.is_empty() {
        &tp_inline[..tp_inline_len]
    } else {
        &tp_spill
    };

    let mut ranked: Vec<(u32, f64)> = Vec::new();
    let mut merge_scratch: Vec<(u32, f64)> = Vec::new();
    score_bm25_into(
        idx.docs.len(),
        avg_dl,
        term_postings,
        |d| idx.docs[d].tok_count,
        &mut ranked,
        &mut merge_scratch,
    );
    let needle_bytes = needle.as_bytes();
    for (did, sc) in &mut ranked {
        let doc = &idx.docs[*did as usize];
        if find_ascii_ci_pos(doc.path.as_bytes(), needle_bytes).is_some() {
            *sc += 1.5;
        }
    }
    select_top_k_ranked_in_place(&mut ranked, lim);

    let mut hits = Vec::with_capacity(ranked.len());
    for (did, sc) in ranked {
        let doc = &idx.docs[did as usize];
        let (line, snippet) = find_best_line(&doc.text, needle, &qterms);
        hits.push(IndexHit {
            path: doc.path.clone(),
            line,
            score: sc as f32,
            snippet,
        });
    }
    Ok((hits, cpu::now_nanos().saturating_sub(t0) / 1000))
}
