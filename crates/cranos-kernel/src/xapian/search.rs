use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    XapianScoreTable, XapianTermArena, adjust_xapian_path_score,
};
use cranos_runtime::xapian_hwid_hotpath::{
    extract_docdata_path, pack_docid, simple_english_stem_into, tokenize_query_into,
};

use super::btree::{GlassIndex, XapianBlockReader};
use super::postings::MAX_POSTINGS_PER_TERM;

impl GlassIndex {
    /// Runs a multi-word ranked search against this Xapian Glass index.
    /// Returns `(zim_ns_slash_url, score)` pairs sorted descending by relevance.
    pub fn search(
        &mut self,
        query: &str,
        limit: usize,
        read_fn: XapianBlockReader<'_>,
    ) -> Vec<(String, f32)> {
        if limit == 0 {
            return Vec::new();
        }
        let mut tokens = Vec::with_capacity(8);
        tokenize_query_into(query, &mut tokens);
        if tokens.is_empty() {
            return Vec::new();
        }
        let want_users = tokens.iter().any(|t| t == "user" || t == "users");

        // Resolve exact lowercase term (or Z-stemmed fallback) into a contiguous arena and sort rarest first.
        let mut resolved = XapianTermArena::with_capacity(tokens.len());
        let mut stem_buf = String::with_capacity(32);
        let mut tag_scratch = Vec::with_capacity(128);
        for tok in &tokens {
            if let Some(tf) = self.peek_term_freq_into(tok.as_bytes(), read_fn, &mut tag_scratch) {
                resolved.push(tok.as_bytes(), tf, &tag_scratch);
            } else if simple_english_stem_into(tok, &mut stem_buf)
                && let Some(tf) =
                    self.peek_term_freq_into(stem_buf.as_bytes(), read_fn, &mut tag_scratch)
            {
                resolved.push(stem_buf.as_bytes(), tf, &tag_scratch);
            }
        }
        if resolved.is_empty() {
            return Vec::new();
        }
        resolved.sort_by_tf();

        let n_docs = (self.docdata.num_entries as f64).max(1.0);
        let seed_cap = if resolved.len() == 1 {
            (limit * 8).clamp(48, 256)
        } else {
            MAX_POSTINGS_PER_TERM
        };
        let mut scores = XapianScoreTable::with_capacity(seed_cap.min(1024));
        let mut posts = Vec::with_capacity(seed_cap.min(512));
        let mut seek_buf = Vec::with_capacity(64);
        let mut ckey_buf = Vec::with_capacity(64);
        let mut ctag_buf = Vec::with_capacity(512);

        for ti in 0..resolved.len() {
            let Some((term, tf, first_tag)) = resolved.entry(ti) else {
                break;
            };
            let idf = libm::log((n_docs + 1.0) / (tf as f64 + 1.0) + 1.0) as f32;
            let cap = if ti == 0 {
                seed_cap
            } else {
                MAX_POSTINGS_PER_TERM
            };
            self.fetch_term_postings_into(
                term,
                first_tag,
                cap,
                read_fn,
                &mut posts,
                &mut seek_buf,
                &mut ckey_buf,
                &mut ctag_buf,
            );
            if ti == 0 {
                scores.seed_term(&posts, idf);
            } else {
                scores.accumulate_term(&posts, idf, limit);
            }
        }

        let inspect_cap = (limit * 6).clamp(24, 96);
        let top_ranked = scores.rank_top_k(inspect_cap);
        let mut candidates: Vec<(u32, String, f32)> = Vec::with_capacity(top_ranked.len());
        let mut doc_buf = Vec::with_capacity(256);
        for &(did, cnt, base_score) in top_ranked {
            let (pk, plen) = pack_docid(did);
            let Ok(true) = self.lookup_exact_into(self.docdata, &pk[..plen], read_fn, &mut doc_buf)
            else {
                continue;
            };
            let Some(path) = extract_docdata_path(&doc_buf) else {
                continue;
            };
            let adj = adjust_xapian_path_score(cnt, base_score, path, want_users);
            candidates.push((did, String::from(path), adj));
        }

        if crate::ring3_core_services::ring3_ready() && !candidates.is_empty() {
            let mut doc_inputs = Vec::with_capacity(candidates.len());
            for (idx, (_, path, adj)) in candidates.iter().enumerate() {
                let scaled = if *adj > 0.0 {
                    ((*adj * 16.0).min(1_000_000.0)) as u32
                } else {
                    1
                };
                doc_inputs.push(cranos_runtime::ring3_services::Ring3XapianDocInput {
                    doc_id: idx as u32,
                    base_score: scaled,
                    path: path.as_bytes(),
                });
            }
            if let Some(rank) =
                crate::ring3_core_services::rank_xapian_candidates_ring3(query, limit, &doc_inputs)
                && !rank.hits.is_empty()
            {
                let mut results: Vec<(String, f32)> = Vec::with_capacity(rank.hits.len());
                for hit in rank.hits {
                    if let Some((_, path, adj)) = candidates.get(hit.doc_id as usize) {
                        results.push((path.clone(), *adj));
                    }
                }
                if !results.is_empty() {
                    return results;
                }
            }
        }

        let mut results: Vec<(String, f32)> = candidates
            .into_iter()
            .map(|(_, path, adj)| (path, adj))
            .collect();
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        results.truncate(limit);
        results
    }
}
