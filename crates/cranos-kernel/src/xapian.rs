//! Pure-Rust read-only single-file Xapian Glass B-tree reader.
//!
//! Reads Kiwix `X/title/xapian` and `X/fulltext/xapian` uncompressed blobs directly off
//! NVMe or SATA AHCI block storage (including multi-gigabyte indices such as the 3.35 GB
//! Wikipedia and 11.2 GB StackOverflow title indices) using a bounded 512 KiB LRU block
//! cache and zero full-index scans.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const GLASS_MAGIC: &[u8; 16] = b"\x0f\rXapian Glass\x04n";
const DIR_START: usize = 11;
const BLOCK_CACHE_CAP: usize = 64; // 64 * 8 KiB = 512 KiB max per open index
const MAX_POSTINGS_PER_TERM: usize = 6_000;
const MAX_CHUNKS_PER_TERM: usize = 24;

#[derive(Clone, Copy, Default)]
struct TableRoot {
    root: u32,
    level: u8,
    num_entries: u64,
    block_size: usize,
}

pub struct GlassIndex {
    blob_offset: u64,
    blob_len: u64,
    postlist: TableRoot,
    docdata: TableRoot,
    block_cache: Vec<(u32, Vec<u8>)>,
}

#[inline]
fn be16(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

#[inline]
fn be32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn unpack_uint(b: &[u8], pos: &mut usize) -> Option<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        if shift < 64 {
            res |= ((c & 0x7F) as u64) << shift;
        }
        if c < 0x80 {
            return Some(res);
        }
        shift += 7;
        if shift > 70 {
            return None;
        }
    }
    None
}

/// Exact Xapian Glass `pack_uint_preserving_sort` for 32-bit docids.
fn pack_docid(v: u32) -> ([u8; 5], usize) {
    if v < 0x0000_8000 {
        ([(v >> 8) as u8, v as u8, 0, 0, 0], 2)
    } else if v < 0x0040_0000 {
        (
            [0x80 | ((v >> 16) as u8), (v >> 8) as u8, v as u8, 0, 0],
            3,
        )
    } else if v < 0x2000_0000 {
        (
            [
                0xC0 | ((v >> 24) as u8),
                (v >> 16) as u8,
                (v >> 8) as u8,
                v as u8,
                0,
            ],
            4,
        )
    } else {
        (
            [
                0xE0,
                (v >> 24) as u8,
                (v >> 16) as u8,
                (v >> 8) as u8,
                v as u8,
            ],
            5,
        )
    }
}

fn unpack_docid(b: &[u8]) -> Option<u32> {
    match *b {
        [a, c] if a < 0x80 => Some(((a as u32) << 8) | (c as u32)),
        [a, c, d] if (a & 0xC0) == 0x80 => {
            Some((((a & 0x3F) as u32) << 16) | ((c as u32) << 8) | (d as u32))
        }
        [a, c, d, e] if (a & 0xE0) == 0xC0 => Some(
            (((a & 0x1F) as u32) << 24) | ((c as u32) << 16) | ((d as u32) << 8) | (e as u32),
        ),
        [0xE0, c, d, e, f] => Some(u32::from_be_bytes([c, d, e, f])),
        _ => None,
    }
}

fn simple_english_stem(tok: &str) -> Option<String> {
    let b = tok.as_bytes();
    if b.len() < 4 || !b.iter().all(|c| c.is_ascii_lowercase()) {
        return None;
    }
    let stem = if let Some(s) = tok.strip_suffix("ing")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix("ies")
        && s.len() >= 2
    {
        return Some(format!("Z{}i", s));
    } else if let Some(s) = tok.strip_suffix("ed")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix("es")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix('s')
        && s.len() >= 3
        && !s.ends_with('s')
    {
        s
    } else {
        tok
    };
    Some(format!("Z{}", stem))
}

fn tokenize_query(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in q.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '+' || ch == '#' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if !out.contains(&cur) {
                out.push(core::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            if out.len() >= 8 {
                break;
            }
        }
    }
    if !cur.is_empty() && !out.contains(&cur) && out.len() < 8 {
        out.push(cur);
    }
    out
}

fn branch_item(blk: &[u8], idx: usize) -> Option<(&[u8], u32)> {
    let doff = DIR_START + idx * 2;
    if doff + 2 > blk.len() {
        return None;
    }
    let off = be16(blk, doff) as usize;
    if off + 4 > blk.len() {
        return None;
    }
    let child = be32(blk, off);
    if idx == 0 {
        return Some((&[], child));
    }
    if off + 5 > blk.len() {
        return None;
    }
    let klen = blk[off + 4] as usize;
    if off + 5 + klen > blk.len() {
        return None;
    }
    Some((&blk[off + 5..off + 5 + klen], child))
}

fn leaf_item_raw(blk: &[u8], idx: usize) -> Option<(&[u8], &[u8], bool, bool)> {
    let doff = DIR_START + idx * 2;
    if doff + 2 > blk.len() {
        return None;
    }
    let off = be16(blk, doff) as usize;
    if off + 3 > blk.len() {
        return None;
    }
    let hdr = be16(blk, off);
    let compressed = (hdr & 0x8000) != 0;
    let is_single = (hdr & 0x6000) == 0x6000;
    let sz = (hdr & 0x1FFF) as usize;
    let klen = blk[off + 2] as usize;
    if klen > sz || off + 3 + sz > blk.len() {
        return None;
    }
    let key = &blk[off + 3..off + 3 + klen];
    let tag = &blk[off + 3 + klen..off + 3 + sz];
    Some((key, tag, compressed, is_single))
}

fn decode_tag(tag: &[u8], compressed: bool) -> Option<Vec<u8>> {
    if !compressed {
        return Some(tag.to_vec());
    }
    miniz_oxide::inflate::decompress_to_vec_with_limit(tag, 128 * 1024).ok()
}

fn parse_chunk_postings(
    tag: &[u8],
    is_first_chunk: bool,
    cont_first_did: u32,
    out: &mut Vec<(u32, u16)>,
    cap: usize,
) -> Option<(u64, u32, bool)> {
    let mut p = 0usize;
    let (tf, mut did) = if is_first_chunk {
        let tf = unpack_uint(tag, &mut p)?;
        let _cf = unpack_uint(tag, &mut p)?;
        let first_m1 = unpack_uint(tag, &mut p)?;
        (tf, (first_m1 as u32).saturating_add(1))
    } else {
        (0, cont_first_did)
    };
    if p >= tag.len() {
        return None;
    }
    let is_last = tag[p] == b'1';
    p += 1;
    let inc_to_last = unpack_uint(tag, &mut p)? as u32;
    let chunk_last = did.saturating_add(inc_to_last);
    let wdf0 = unpack_uint(tag, &mut p)?;
    if out.len() < cap {
        out.push((did, wdf0.min(u16::MAX as u64) as u16));
    }
    while p < tag.len() && out.len() < cap {
        let Some(delta) = unpack_uint(tag, &mut p) else {
            break;
        };
        let Some(wdf) = unpack_uint(tag, &mut p) else {
            break;
        };
        did = did.saturating_add((delta as u32).saturating_add(1));
        out.push((did, wdf.min(u16::MAX as u64) as u16));
    }
    Some((tf, chunk_last, is_last))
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
        if &hdr[..16] != GLASS_MAGIC {
            return Err(String::from("unsupported Xapian format (expected Glass)"));
        }
        let mut p = 32usize;
        let _rev = unpack_uint(&hdr, &mut p).ok_or_else(|| String::from("bad Glass revision"))?;
        let mut tables = [TableRoot::default(); 6];
        for tbl in &mut tables {
            let root = unpack_uint(&hdr, &mut p).ok_or_else(|| String::from("bad Glass root"))?;
            if p >= hdr.len() {
                return Err(String::from("truncated Glass header"));
            }
            let fl_lvl = hdr[p];
            p += 1;
            let num_entries =
                unpack_uint(&hdr, &mut p).ok_or_else(|| String::from("bad Glass count"))?;
            if p + 2 > hdr.len() {
                return Err(String::from("truncated Glass block_size"));
            }
            let bs_code = hdr[p] as usize;
            p += 2; // block_size code + compress_min
            let fl_len =
                unpack_uint(&hdr, &mut p).ok_or_else(|| String::from("bad Glass freelist"))?
                    as usize;
            if p + fl_len > hdr.len() {
                return Err(String::from("truncated Glass freelist"));
            }
            p += fl_len;
            let block_size = if bs_code > 0 { bs_code * 2048 } else { 8192 };
            if !(2048..=65536).contains(&block_size) {
                return Err(String::from("invalid Glass block size"));
            }
            let root_is_fake = (fl_lvl & 1) != 0;
            *tbl = TableRoot {
                root: root as u32,
                level: fl_lvl >> 2,
                num_entries: if root_is_fake { 0 } else { num_entries },
                block_size,
            };
        }
        if tables[0].num_entries == 0 || tables[1].num_entries == 0 {
            return Err(String::from("empty Xapian Glass index"));
        }
        Ok(Self {
            blob_offset,
            blob_len,
            postlist: tables[0],
            docdata: tables[1],
            block_cache: Vec::with_capacity(BLOCK_CACHE_CAP),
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
        let mut buf = vec![0u8; bs];
        read_fn(self.blob_offset + rel, &mut buf)?;
        if self.block_cache.len() >= BLOCK_CACHE_CAP {
            self.block_cache.remove(0);
        }
        self.block_cache.push((blk_num, buf));
        Ok(self.block_cache[self.block_cache.len() - 1].1.as_slice())
    }

    fn descend_to_leaf(
        &mut self,
        tbl: TableRoot,
        key: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<u32, String> {
        let mut blk = tbl.root;
        for _ in 0..tbl.level {
            let data = self.read_block(blk, tbl.block_size, read_fn)?;
            if data.len() < DIR_START {
                return Err(String::from("short Glass branch block"));
            }
            let dir_end = (be16(data, 9) as usize).min(data.len());
            if dir_end <= DIR_START {
                return Err(String::from("empty Glass branch block"));
            }
            let n = (dir_end - DIR_START) / 2;
            let mut lo = 0usize;
            let mut hi = n;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                let Some((mk, _)) = branch_item(data, mid) else {
                    return Err(String::from("corrupt Glass branch item"));
                };
                if mk <= key {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let Some((_, child)) = branch_item(data, lo) else {
                return Err(String::from("missing Glass child"));
            };
            blk = child;
        }
        Ok(blk)
    }

    fn lookup_exact(
        &mut self,
        tbl: TableRoot,
        key: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Option<Vec<u8>>, String> {
        let leaf = self.descend_to_leaf(tbl, key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        let dir_end = (be16(data, 9) as usize).min(data.len());
        if dir_end <= DIR_START {
            return Ok(None);
        }
        let n = (dir_end - DIR_START) / 2;
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let Some((mk, _, _, _)) = leaf_item_raw(data, mid) else {
                return Ok(None);
            };
            if mk < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < n
            && let Some((mk, tag, comp, single)) = leaf_item_raw(data, lo)
            && mk == key
            && single
        {
            return Ok(decode_tag(tag, comp));
        }
        Ok(None)
    }

    /// Finds the first key `>= seek_key` whose prefix is `prefix`, returning `(key, decoded_tag)`.
    fn lookup_ge_prefix(
        &mut self,
        tbl: TableRoot,
        seek_key: &[u8],
        prefix: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        let leaf = self.descend_to_leaf(tbl, seek_key, read_fn)?;
        let data = self.read_block(leaf, tbl.block_size, read_fn)?;
        let dir_end = (be16(data, 9) as usize).min(data.len());
        if dir_end <= DIR_START {
            return Ok(None);
        }
        let n = (dir_end - DIR_START) / 2;
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let Some((mk, _, _, _)) = leaf_item_raw(data, mid) else {
                return Ok(None);
            };
            if mk < seek_key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < n
            && let Some((mk, tag, comp, single)) = leaf_item_raw(data, lo)
            && mk.starts_with(prefix)
            && single
            && let Some(dec) = decode_tag(tag, comp)
        {
            return Ok(Some((mk.to_vec(), dec)));
        }
        Ok(None)
    }

    fn peek_term_freq(
        &mut self,
        term: &[u8],
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Option<(u64, Vec<u8>)> {
        let tag = self.lookup_exact(self.postlist, term, read_fn).ok()??;
        let mut p = 0usize;
        let tf = unpack_uint(&tag, &mut p)?;
        Some((tf, tag))
    }

    fn fetch_term_postings(
        &mut self,
        term: &[u8],
        first_tag: &[u8],
        cap: usize,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> (u64, Vec<(u32, u16)>) {
        let mut posts = Vec::new();
        let Some((tf, mut last_did, mut is_last)) =
            parse_chunk_postings(first_tag, true, 0, &mut posts, cap)
        else {
            return (0, posts);
        };
        if is_last || posts.len() >= cap {
            return (tf, posts);
        }
        let mut prefix = Vec::with_capacity(term.len() + 1);
        prefix.extend_from_slice(term);
        prefix.push(0);
        for _ in 0..MAX_CHUNKS_PER_TERM {
            if is_last || posts.len() >= cap {
                break;
            }
            let (pd, plen) = pack_docid(last_did.saturating_add(1));
            let mut seek = Vec::with_capacity(prefix.len() + plen);
            seek.extend_from_slice(&prefix);
            seek.extend_from_slice(&pd[..plen]);
            let Ok(Some((ckey, ctag))) =
                self.lookup_ge_prefix(self.postlist, &seek, &prefix, read_fn)
            else {
                break;
            };
            let Some(c_first) = unpack_docid(&ckey[prefix.len()..]) else {
                break;
            };
            let Some((_, next_last, next_is_last)) =
                parse_chunk_postings(&ctag, false, c_first, &mut posts, cap)
            else {
                break;
            };
            if next_last <= last_did {
                break;
            }
            last_did = next_last;
            is_last = next_is_last;
        }
        (tf, posts)
    }

    /// Runs a multi-word ranked search against this Xapian Glass index.
    /// Returns `(zim_ns_slash_url, score)` pairs sorted descending by relevance.
    pub fn search(
        &mut self,
        query: &str,
        limit: usize,
        read_fn: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Vec<(String, f32)> {
        let tokens = tokenize_query(query);
        if tokens.is_empty() || limit == 0 {
            return Vec::new();
        }
        let want_users = tokens.iter().any(|t| t == "user" || t == "users");

        // Resolve exact lowercase term (or Z-stemmed fallback) and sort rarest first.
        let mut resolved: Vec<(Vec<u8>, u64, Vec<u8>)> = Vec::new();
        for tok in &tokens {
            if let Some((tf, tag)) = self.peek_term_freq(tok.as_bytes(), read_fn) {
                resolved.push((tok.as_bytes().to_vec(), tf, tag));
            } else if let Some(stemmed) = simple_english_stem(tok)
                && let Some((tf, tag)) = self.peek_term_freq(stemmed.as_bytes(), read_fn)
            {
                resolved.push((stemmed.into_bytes(), tf, tag));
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

        for (ti, (term, tf, first_tag)) in resolved.iter().enumerate() {
            let idf = libm::log((n_docs + 1.0) / (*tf as f64 + 1.0) + 1.0) as f32;
            let cap = if ti == 0 {
                seed_cap
            } else {
                MAX_POSTINGS_PER_TERM
            };
            let (_, posts) = self.fetch_term_postings(term, first_tag, cap, read_fn);
            if ti == 0 {
                for (did, wdf) in posts {
                    let s = idf * (1.0 + libm::log1p(wdf as f64) as f32);
                    scores.insert(did, (1, s));
                }
            } else {
                let mut matched_any = false;
                for (did, wdf) in &posts {
                    if let Some(entry) = scores.get_mut(did) {
                        entry.0 = entry.0.saturating_add(1);
                        entry.1 += idf * (1.0 + libm::log1p(*wdf as f64) as f32);
                        matched_any = true;
                    }
                }
                // If intersection with the first term is sparse, add top docs from this term too.
                if !matched_any || scores.len() < limit * 2 {
                    for (did, wdf) in posts.into_iter().take(256) {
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
        let mut results: Vec<(String, f32)> = Vec::new();
        for (did, cnt, base_score) in ranked.into_iter().take(inspect_cap) {
            let (pk, plen) = pack_docid(did);
            let Ok(Some(raw)) = self.lookup_exact(self.docdata, &pk[..plen], read_fn) else {
                continue;
            };
            let line = raw
                .split(|&b| b == 0 || b == b'\n' || b == b'\r')
                .next()
                .unwrap_or(&[]);
            let Ok(path) = core::str::from_utf8(line) else {
                continue;
            };
            let path = path.trim();
            if path.is_empty() {
                continue;
            }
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
