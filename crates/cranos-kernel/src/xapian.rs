//! Pure-Rust read-only single-file Xapian Glass B-tree reader.
//!
//! Reads Kiwix `X/title/xapian` and `X/fulltext/xapian` uncompressed blobs directly off
//! NVMe or SATA AHCI block storage (including multi-gigabyte indices such as the 3.35 GB
//! Wikipedia and 11.2 GB StackOverflow title indices) using a bounded 512 KiB LRU block
//! cache and zero full-index scans.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::xapian_hwid_hotpath::{
    GlassTableRoot, extract_docdata_path, glass_branch_child, glass_leaf_lookup_exact,
    glass_leaf_lookup_ge_prefix, pack_docid, parse_chunk_postings, parse_glass_header,
    simple_english_stem_into, tokenize_query_into, unpack_docid, unpack_uint,
};

const BLOCK_CACHE_CAP: usize = 64; // 64 * 8 KiB = 512 KiB max per open index
const MAX_POSTINGS_PER_TERM: usize = 6_000;
const MAX_CHUNKS_PER_TERM: usize = 24;

pub struct GlassIndex {
    blob_offset: u64,
    blob_len: u64,
    postlist: GlassTableRoot,
    docdata: GlassTableRoot,
    block_cache: Vec<(u32, Vec<u8>)>,
    spare_block: Option<Vec<u8>>,
}

fn decode_tag_into(tag: &[u8], compressed: bool, out: &mut Vec<u8>) -> bool {
    out.clear();
    if !compressed {
        out.extend_from_slice(tag);
        return true;
    }
    let Ok(dec) = miniz_oxide::inflate::decompress_to_vec_with_limit(tag, 128 * 1024) else {
        return false;
    };
    *out = dec;
    true
}

impl GlassIndex {
    pub fn open(
        blob_offset: u64,
        blob_len: u64,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        if blob_len < 512 {
            return Err(String::from("Xapian blob too small"));
        }
        let mut hdr = [0u8; 512];
        read_fn(blob_offset, &mut hdr)?;
        let tables = parse_glass_header(&hdr).map_err(String::from)?;
        Ok(Self {
            blob_offset,
            blob_len,
            postlist: tables[0],
            docdata: tables[1],
            block_cache: Vec::with_capacity(BLOCK_CACHE_CAP),
            spare_block: None,
        })
    }

    fn read_block<'a>(
        &'a mut self,
        blk_num: u32,
        bs: usize,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<&'a [u8], String> {
        if let Some(pos) = self.block_cache.iter().position(|(b, _)| *b == blk_num) {
            if pos + 1 < self.block_cache.len() {
                let entry = self.block_cache.remove(pos);
                self.block_cache.push(entry);
            }
            return Ok(self.block_cache[self.block_cache.len() - 1].1.as_slice());
        }
        let rel = (blk_num as u64).saturating_mul(bs as u64);
        if rel.saturating_add(bs as u64) > self.blob_len {
            return Err(String::from("Xapian block out of range"));
        }
        let mut buf = if let Some(mut spare) = self.spare_block.take() {
            spare.resize(bs, 0);
            spare
        } else if self.block_cache.len() >= BLOCK_CACHE_CAP {
            let (_, mut evicted) = self.block_cache.remove(0);
            evicted.resize(bs, 0);
            evicted
        } else {
            vec![0u8; bs]
        };
        if let Err(err) = read_fn(self.blob_offset + rel, &mut buf) {
            self.spare_block = Some(buf);
            return Err(err);
        }
        self.block_cache.push((blk_num, buf));
        Ok(self.block_cache[self.block_cache.len() - 1].1.as_slice())
    }

    fn descend_to_leaf(
        &mut self,
        tbl: GlassTableRoot,
        key: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<u32, String> {
        let mut blk = tbl.root;
        for _ in 0..tbl.level {
            let data = self.read_block(blk, tbl.block_size, read_fn)?;
            blk = glass_branch_child(data, key).map_err(String::from)?;
        }
        Ok(blk)
    }

    fn lookup_exact_into(
        &mut self,
        tbl: GlassTableRoot,
        key: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
        out: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let leaf = self.descend_to_leaf(tbl, key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        if let Some((tag, comp)) = glass_leaf_lookup_exact(data, key) {
            return Ok(decode_tag_into(tag, comp, out));
        }
        Ok(false)
    }

    /// Finds the first key `>= seek_key` whose prefix is `prefix`, writing `(key, decoded_tag)`
    /// into caller-owned scratch buffers with zero allocations on uncompressed hits.
    fn lookup_ge_prefix_into(
        &mut self,
        tbl: GlassTableRoot,
        seek_key: &[u8],
        prefix: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
        key_out: &mut Vec<u8>,
        tag_out: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let leaf = self.descend_to_leaf(tbl, seek_key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        if let Some((mk, tag, comp)) = glass_leaf_lookup_ge_prefix(data, seek_key, prefix) {
            key_out.clear();
            key_out.extend_from_slice(mk);
            return Ok(decode_tag_into(tag, comp, tag_out));
        }
        Ok(false)
    }

    fn peek_term_freq(
        &mut self,
        term: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Option<(u64, Vec<u8>)> {
        let mut tag = Vec::new();
        if !self.lookup_exact_into(self.postlist, term, read_fn, &mut tag).ok()? {
            return None;
        }
        let mut p = 0usize;
        let tf = unpack_uint(&tag, &mut p)?;
        Some((tf, tag))
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_term_postings_into(
        &mut self,
        term: &[u8],
        first_tag: &[u8],
        cap: usize,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
        posts: &mut Vec<(u32, u16)>,
        seek: &mut Vec<u8>,
        ckey: &mut Vec<u8>,
        ctag: &mut Vec<u8>,
    ) -> u64 {
        posts.clear();
        let Some((tf, mut last_did, mut is_last)) =
            parse_chunk_postings(first_tag, true, 0, posts, cap)
        else {
            return 0;
        };
        if is_last || posts.len() >= cap {
            return tf;
        }
        let prefix_len = term.len() + 1;
        seek.clear();
        seek.reserve(prefix_len + 5);
        seek.extend_from_slice(term);
        seek.push(0);
        for _ in 0..MAX_CHUNKS_PER_TERM {
            if is_last || posts.len() >= cap {
                break;
            }
            let (pd, plen) = pack_docid(last_did.saturating_add(1));
            seek.truncate(prefix_len);
            seek.extend_from_slice(&pd[..plen]);
            let found = self.lookup_ge_prefix_into(
                self.postlist,
                seek,
                &seek[..prefix_len],
                read_fn,
                ckey,
                ctag,
            );
            let Ok(true) = found else {
                break;
            };
            let Some(c_first) = unpack_docid(&ckey[prefix_len..]) else {
                break;
            };
            let Some((_, next_last, next_is_last)) =
                parse_chunk_postings(ctag, false, c_first, posts, cap)
            else {
                break;
            };
            if next_last <= last_did {
                break;
            }
            last_did = next_last;
            is_last = next_is_last;
        }
        tf
    }

    /// Runs a multi-word ranked search against this Xapian Glass index.
    /// Returns `(zim_ns_slash_url, score)` pairs sorted descending by relevance.
    pub fn search(
        &mut self,
        query: &str,
        limit: usize,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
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

        // Resolve exact lowercase term (or Z-stemmed fallback) and sort rarest first.
        let mut resolved: Vec<(Vec<u8>, u64, Vec<u8>)> = Vec::with_capacity(tokens.len());
        let mut stem_buf = String::with_capacity(32);
        for tok in &tokens {
            if let Some((tf, tag)) = self.peek_term_freq(tok.as_bytes(), read_fn) {
                resolved.push((tok.as_bytes().to_vec(), tf, tag));
            } else if simple_english_stem_into(tok, &mut stem_buf)
                && let Some((tf, tag)) = self.peek_term_freq(stem_buf.as_bytes(), read_fn)
            {
                resolved.push((stem_buf.as_bytes().to_vec(), tf, tag));
            }
        }
        if resolved.is_empty() {
            return Vec::new();
        }
        resolved.sort_by_key(|(_, tf, _)| *tf);

        let n_docs = (self.docdata.num_entries as f64).max(1.0);
        let mut scores: BTreeMap<u32, (u8, f32)> = BTreeMap::new();
        let seed_cap = if resolved.len() == 1 {
            (limit * 8).clamp(48, 256)
        } else {
            MAX_POSTINGS_PER_TERM
        };
        let mut posts = Vec::with_capacity(seed_cap.min(512));
        let mut seek_buf = Vec::with_capacity(64);
        let mut ckey_buf = Vec::with_capacity(64);
        let mut ctag_buf = Vec::with_capacity(512);

        for (ti, (term, tf, first_tag)) in resolved.iter().enumerate() {
            let idf = libm::log((n_docs + 1.0) / (*tf as f64 + 1.0) + 1.0) as f32;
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
                for &(did, wdf) in &posts {
                    let s = idf * (1.0 + libm::log1p(wdf as f64) as f32);
                    scores.insert(did, (1, s));
                }
            } else {
                let mut matched_any = false;
                for &(did, wdf) in &posts {
                    if let Some(entry) = scores.get_mut(&did) {
                        entry.0 = entry.0.saturating_add(1);
                        entry.1 += idf * (1.0 + libm::log1p(wdf as f64) as f32);
                        matched_any = true;
                    }
                }
                // If intersection with the first term is sparse, add top docs from this term too.
                if !matched_any || scores.len() < limit * 2 {
                    for &(did, wdf) in posts.iter().take(256) {
                        scores.entry(did).or_insert_with(|| {
                            let s = idf * (1.0 + libm::log1p(wdf as f64) as f32);
                            (1, s)
                        });
                    }
                }
            }
        }

        let mut ranked: Vec<(u32, u8, f32)> = scores
            .into_iter()
            .map(|(did, (cnt, sc))| (did, cnt, sc))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(core::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });

        let inspect_cap = (limit * 6).clamp(24, 96);
        let mut results: Vec<(String, f32)> = Vec::with_capacity(inspect_cap.min(ranked.len()));
        let mut doc_buf = Vec::with_capacity(256);
        for (did, cnt, base_score) in ranked.into_iter().take(inspect_cap) {
            let (pk, plen) = pack_docid(did);
            let Ok(true) = self.lookup_exact_into(self.docdata, &pk[..plen], read_fn, &mut doc_buf)
            else {
                continue;
            };
            let Some(path) = extract_docdata_path(&doc_buf) else {
                continue;
            };
            let mut adj = (cnt as f32) * 100.0 + base_score;
            if !want_users && (path.starts_with("C/users/") || path.starts_with("A/users/")) {
                adj -= 80.0;
            } else if path.starts_with("C/questions/") || path.starts_with("A/question/") {
                adj += 15.0;
            }
            results.push((String::from(path), adj));
        }
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        results.truncate(limit);
        results
    }
}
