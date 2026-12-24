//! RAM-resident trigram substring and Okapi BM25 full-text NVMe search index.
//!
//! Indexes UTF-8 source, configuration, and log files from mounted `ext4` and Windows `NTFS`
//! partitions directly into RAM so subsequent agent queries run with zero disk I/O.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu;
use crate::ext4;
use crate::ntfs;
use crate::openai::json_escape_strict;

const MAX_FILE_BYTES: usize = 512 * 1024;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "build",
    "__pycache__",
    ".cache",
    "dist",
    ".cargo",
    "proc",
    "sys",
    "dev",
    "run",
    "$Recycle.Bin",
    "System Volume Information",
    "WinSxS",
];

struct IndexedDoc {
    path: String,
    text: String,
    tok_count: u32,
}

/// Single ranked search hit returned by the RAM index.
#[derive(Clone)]
pub struct IndexHit {
    pub path: String,
    pub line: usize,
    pub score: f32,
    pub snippet: String,
}

/// Summary metrics for an indexing pass or active index snapshot.
#[derive(Clone)]
pub struct IndexStats {
    pub root: String,
    pub docs: usize,
    pub bytes: usize,
    pub trigrams: usize,
    pub terms: usize,
    pub skipped: usize,
    pub elapsed_ms: u64,
}

struct RamSearchIndex {
    root: String,
    docs: Vec<IndexedDoc>,
    total_bytes: usize,
    total_tokens: u64,
    skipped: usize,
    elapsed_ms: u64,
    /// Lowercased ASCII 3-gram `(b0<<16)|(b1<<8)|b2` -> sorted unique `doc_id`s.
    trigrams: BTreeMap<u32, Vec<u32>>,
    /// Lowercased identifier/word -> `(doc_id, term_freq)` postings (sorted by `doc_id`).
    terms: BTreeMap<String, Vec<(u32, u16)>>,
}

static mut INDEX: Option<RamSearchIndex> = None;

#[inline]
fn pack_trigram(a: u8, b: u8, c: u8) -> u32 {
    ((a as u32) << 16) | ((b as u32) << 8) | (c as u32)
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_probably_binary(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(512)];
    if probe.contains(&0) {
        return true;
    }
    let ctrl = probe
        .iter()
        .filter(|&&b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    !probe.is_empty() && ctrl * 8 > probe.len()
}

fn should_skip_dir(name: &str) -> bool {
    SKIP_DIRS.iter().any(|&s| s.eq_ignore_ascii_case(name))
}

fn should_skip_ext(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    for ext in [
        ".gguf", ".bin", ".efi", ".iso", ".img", ".png", ".jpg", ".jpeg", ".gif", ".webp",
        ".bmp", ".mp4", ".mkv", ".mp3", ".wav", ".ogg", ".zip", ".tar", ".gz", ".zst", ".xz",
        ".7z", ".rlib", ".rmeta", ".so", ".dll", ".exe", ".o", ".a", ".pdf", ".ttf", ".otf",
        ".woff", ".woff2", ".class", ".pyc", ".lock",
    ] {
        if lower.ends_with(ext) {
            return true;
        }
    }
    false
}

fn tokenize_lower(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_word_byte(bytes[i]) {
            let start = i;
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
            let len = i - start;
            if (2..=48).contains(&len) {
                let mut tok = String::with_capacity(len);
                for &b in &bytes[start..i] {
                    tok.push(b.to_ascii_lowercase() as char);
                }
                out.push(tok);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn index_doc(idx: &mut RamSearchIndex, path: String, text: String) {
    let doc_id = idx.docs.len() as u32;
    idx.total_bytes += text.len();

    // 1. Unique ASCII trigrams for fast exact substring prefiltering.
    let bytes = text.as_bytes();
    if bytes.len() >= 3 {
        let mut tris = Vec::with_capacity(bytes.len().min(4096));
        for w in bytes.windows(3) {
            if w[0] >= 0x20 && w[1] >= 0x20 && w[2] >= 0x20 && w[0] < 0x7F && w[1] < 0x7F && w[2] < 0x7F {
                tris.push(pack_trigram(
                    w[0].to_ascii_lowercase(),
                    w[1].to_ascii_lowercase(),
                    w[2].to_ascii_lowercase(),
                ));
            }
        }
        tris.sort_unstable();
        tris.dedup();
        for t in tris {
            idx.trigrams.entry(t).or_default().push(doc_id);
        }
    }

    // 2. Term frequencies for Okapi BM25 ranking.
    let mut tf_map: BTreeMap<String, u16> = BTreeMap::new();
    let mut tok_count = 0u32;
    let mut i = 0usize;
    while i < bytes.len() {
        if is_word_byte(bytes[i]) {
            let start = i;
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
            let len = i - start;
            if (2..=48).contains(&len) {
                tok_count = tok_count.saturating_add(1);
                let mut tok = String::with_capacity(len);
                for &b in &bytes[start..i] {
                    tok.push(b.to_ascii_lowercase() as char);
                }
                let e = tf_map.entry(tok).or_insert(0);
                *e = e.saturating_add(1);
            }
        } else {
            i += 1;
        }
    }
    for (term, tf) in tf_map {
        idx.terms.entry(term).or_default().push((doc_id, tf));
    }

    idx.total_tokens += tok_count as u64;
    idx.docs.push(IndexedDoc {
        path,
        text,
        tok_count,
    });
}

fn join_path(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{}", name)
    } else if dir.ends_with('/') {
        format!("{}{}", dir, name)
    } else {
        format!("{}/{}", dir, name)
    }
}

fn list_dir_entries(
    dir: &str,
    is_ntfs: bool,
    is_other: bool,
) -> Result<Vec<(String, bool, u64)>, &'static str> {
    if is_ntfs {
        ntfs::list_dir(dir)
            .map(|v| v.into_iter().map(|e| (e.name, e.is_dir, e.size)).collect())
    } else if is_other {
        crate::desktop::list_any_dir(dir)
            .map(|v| v.into_iter().map(|e| (e.name, e.is_dir, e.size)).collect())
            .map_err(|_| "the folder has no list")
    } else {
        ext4::list_dir(dir)
            .map(|v| v.into_iter().map(|e| (e.name, e.is_dir, e.size)).collect())
    }
}

fn new_index(root_norm: &str) -> RamSearchIndex {
    RamSearchIndex {
        root: String::from(root_norm),
        docs: Vec::new(),
        total_bytes: 0,
        total_tokens: 0,
        skipped: 0,
        elapsed_ms: 0,
        trigrams: BTreeMap::new(),
        terms: BTreeMap::new(),
    }
}

fn install_index(mut idx: RamSearchIndex, t0: u64) -> IndexStats {
    idx.elapsed_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
    let stats = IndexStats {
        root: idx.root.clone(),
        docs: idx.docs.len(),
        bytes: idx.total_bytes,
        trigrams: idx.trigrams.len(),
        terms: idx.terms.len(),
        skipped: idx.skipped,
        elapsed_ms: idx.elapsed_ms,
    };
    unsafe {
        INDEX = Some(idx);
    }
    stats
}

fn ingest_file_bytes(idx: &mut RamSearchIndex, child: String, raw: Vec<u8>, max_bytes: usize) {
    if is_probably_binary(&raw) {
        idx.skipped += 1;
        return;
    }
    match String::from_utf8(raw) {
        Ok(text) if idx.total_bytes + text.len() <= max_bytes => {
            index_doc(idx, child, text);
        }
        _ => idx.skipped += 1,
    }
}

async fn yield_once() {
    let mut yielded = false;
    core::future::poll_fn(|_| {
        if yielded {
            core::task::Poll::Ready(())
        } else {
            yielded = true;
            core::task::Poll::Pending
        }
    })
    .await;
}

/// Walks `root` on a mounted volume (e.g. `/etc`, `/ntfs0/...`, `/esp0`, `/ram`)
/// and replaces the RAM-resident trigram + BM25 search index.
pub fn build_index(root: &str, max_files: usize, max_mb: usize) -> Result<IndexStats, String> {
    let t0 = cpu::now_nanos();
    let root_norm = if root.trim().is_empty() { "/" } else { root.trim() };
    let volume = cranos_runtime::volume_path::volume_kind(root_norm);
    let is_ntfs = volume == Some("ntfs");
    let is_other = volume.is_some() && !is_ntfs;
    let max_docs = max_files.clamp(1, 32_000);
    let max_bytes = max_mb.clamp(1, 512) * 1024 * 1024;

    let mut idx = new_index(root_norm);
    let mut stack: Vec<(String, usize)> = Vec::new();
    stack.push((String::from(root_norm), 0));
    let mut visited_dirs = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes || visited_dirs >= 8192 {
            break;
        }
        if depth > 14 {
            continue;
        }
        visited_dirs += 1;
        let Ok(entries) = list_dir_entries(&dir, is_ntfs, is_other) else {
            idx.skipped += 1;
            continue;
        };
        for (name, is_dir, size) in entries {
            if name == "." || name == ".." {
                continue;
            }
            let child = join_path(&dir, &name);
            if is_dir {
                if !should_skip_dir(&name) {
                    stack.push((child, depth + 1));
                }
                continue;
            }
            if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes {
                break;
            }
            if size == 0 || size as usize > MAX_FILE_BYTES || should_skip_ext(&name) {
                idx.skipped += 1;
                continue;
            }
            let Ok((raw, _)) = crate::desktop::read_any_bytes(&child, size as usize) else {
                idx.skipped += 1;
                continue;
            };
            ingest_file_bytes(&mut idx, child, raw, max_bytes);
        }
    }

    Ok(install_index(idx, t0))
}

/// Cooperative variant of [`build_index`] that reads one directory or one file per `read_later`
/// step and yields between files so the desktop stays responsive on slow disks or large trees.
pub async fn build_index_later(
    root: String,
    max_files: usize,
    max_mb: usize,
) -> Result<IndexStats, String> {
    let t0 = cpu::now_nanos();
    let root_norm = if root.trim().is_empty() {
        String::from("/")
    } else {
        String::from(root.trim())
    };
    let volume = cranos_runtime::volume_path::volume_kind(&root_norm);
    let is_ntfs = volume == Some("ntfs");
    let is_other = volume.is_some() && !is_ntfs;
    let max_docs = max_files.clamp(1, 32_000);
    let max_bytes = max_mb.clamp(1, 512) * 1024 * 1024;

    let mut idx = new_index(&root_norm);
    let mut stack: Vec<(String, usize)> = Vec::new();
    stack.push((root_norm, 0));
    let mut visited_dirs = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes || visited_dirs >= 8192 {
            break;
        }
        if depth > 14 {
            continue;
        }
        visited_dirs += 1;
        let Ok(entries) =
            crate::read_later::read_later(|| list_dir_entries(&dir, is_ntfs, is_other)).await
        else {
            idx.skipped += 1;
            continue;
        };
        for (name, is_dir, size) in entries {
            if name == "." || name == ".." {
                continue;
            }
            let child = join_path(&dir, &name);
            if is_dir {
                if !should_skip_dir(&name) {
                    stack.push((child, depth + 1));
                }
                continue;
            }
            if idx.docs.len() >= max_docs || idx.total_bytes >= max_bytes {
                break;
            }
            if size == 0 || size as usize > MAX_FILE_BYTES || should_skip_ext(&name) {
                idx.skipped += 1;
                continue;
            }
            let Ok((raw, _)) =
                crate::read_later::read_later(|| crate::desktop::read_any_bytes(&child, size as usize))
                    .await
            else {
                idx.skipped += 1;
                continue;
            };
            ingest_file_bytes(&mut idx, child, raw, max_bytes);
            yield_once().await;
        }
    }

    Ok(install_index(idx, t0))
}

/// Returns current RAM index summary metrics, if built.
pub fn stats() -> Option<IndexStats> {
    unsafe {
        (*(&raw const INDEX)).as_ref().map(|idx| IndexStats {
            root: idx.root.clone(),
            docs: idx.docs.len(),
            bytes: idx.total_bytes,
            trigrams: idx.trigrams.len(),
            terms: idx.terms.len(),
            skipped: idx.skipped,
            elapsed_ms: idx.elapsed_ms,
        })
    }
}

fn find_best_line(text: &str, needle_lower: &str, terms: &[String]) -> (usize, String) {
    let mut best_line = 1usize;
    let mut best_hits = 0usize;
    let mut best_text = "";
    for (i, line) in text.lines().enumerate() {
        let lower = line.to_ascii_lowercase();
        if !needle_lower.is_empty() && lower.contains(needle_lower) {
            return (i + 1, line.trim().chars().take(180).collect());
        }
        let mut h = 0usize;
        for t in terms {
            if lower.contains(t.as_str()) {
                h += 1;
            }
        }
        if h > best_hits {
            best_hits = h;
            best_line = i + 1;
            best_text = line.trim();
        }
    }
    if best_text.is_empty() {
        best_text = text.lines().next().unwrap_or("").trim();
    }
    (best_line, best_text.chars().take(180).collect())
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            out.push(a[i]);
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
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
    let idx = unsafe { (*(&raw const INDEX)).as_ref() }
        .ok_or_else(|| String::from("index not built (call index_files or POST /search/index first)"))?;
    if idx.docs.is_empty() {
        return Ok((Vec::new(), cpu::now_nanos().saturating_sub(t0) / 1000));
    }

    let needle_lower = needle.to_ascii_lowercase();
    if mode.eq_ignore_ascii_case("substr") || mode.eq_ignore_ascii_case("trigram") {
        let nb = needle_lower.as_bytes();
        let mut candidates: Option<Vec<u32>> = None;
        if nb.len() >= 3 {
            let mut lists: Vec<&[u32]> = Vec::new();
            for w in nb.windows(3) {
                if w[0] >= 0x20 && w[1] >= 0x20 && w[2] >= 0x20 && w[0] < 0x7F && w[1] < 0x7F && w[2] < 0x7F {
                    let key = pack_trigram(w[0], w[1], w[2]);
                    let Some(pl) = idx.trigrams.get(&key) else {
                        return Ok((Vec::new(), cpu::now_nanos().saturating_sub(t0) / 1000));
                    };
                    lists.push(pl.as_slice());
                }
            }
            lists.sort_by_key(|l| l.len());
            if let Some((&first, rest)) = lists.split_first() {
                let mut acc = first.to_vec();
                for &pl in rest {
                    acc = intersect_sorted(&acc, pl);
                    if acc.is_empty() {
                        break;
                    }
                }
                candidates = Some(acc);
            }
        }

        let mut hits = Vec::new();
        let mut check_doc = |did: usize| -> bool {
            let doc = &idx.docs[did];
            for (li, line) in doc.text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&needle_lower) {
                    hits.push(IndexHit {
                        path: doc.path.clone(),
                        line: li + 1,
                        score: 1.0,
                        snippet: line.trim().chars().take(180).collect(),
                    });
                    return hits.len() >= lim;
                }
            }
            false
        };
        if let Some(cands) = candidates {
            for did in cands {
                if check_doc(did as usize) {
                    break;
                }
            }
        } else {
            for did in 0..idx.docs.len() {
                if check_doc(did) {
                    break;
                }
            }
        }
        return Ok((hits, cpu::now_nanos().saturating_sub(t0) / 1000));
    }

    // Okapi BM25 ranking (k1 = 1.2, b = 0.75) with exact-substring bonus.
    let mut qterms = tokenize_lower(needle);
    qterms.sort();
    qterms.dedup();
    if qterms.is_empty() {
        return query(needle, "substr", lim);
    }

    let n_docs = idx.docs.len() as f64;
    let avg_dl = (idx.total_tokens as f64 / n_docs).max(1.0);
    const K1: f64 = 1.2;
    const B: f64 = 0.75;

    let mut scores: BTreeMap<u32, f64> = BTreeMap::new();
    for term in &qterms {
        let Some(postings) = idx.terms.get(term) else {
            continue;
        };
        let df = postings.len() as f64;
        let idf = libm::log((n_docs - df + 0.5) / (df + 0.5) + 1.0);
        for &(doc_id, tf_u) in postings {
            let tf = tf_u as f64;
            let dl = idx.docs[doc_id as usize].tok_count as f64;
            let denom = tf + K1 * (1.0 - B + B * (dl / avg_dl));
            *scores.entry(doc_id).or_insert(0.0) += idf * (tf * (K1 + 1.0)) / denom;
        }
    }

    let mut ranked: Vec<(u32, f64)> = scores.into_iter().collect();
    for (did, sc) in &mut ranked {
        let doc = &idx.docs[*did as usize];
        if doc.path.to_ascii_lowercase().contains(&needle_lower) {
            *sc += 1.5;
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(lim);

    let mut hits = Vec::with_capacity(ranked.len());
    for (did, sc) in ranked {
        let doc = &idx.docs[did as usize];
        let (line, snippet) = find_best_line(&doc.text, &needle_lower, &qterms);
        hits.push(IndexHit {
            path: doc.path.clone(),
            line,
            score: sc as f32,
            snippet,
        });
    }
    Ok((hits, cpu::now_nanos().saturating_sub(t0) / 1000))
}

pub fn format_stats_json(s: &IndexStats) -> String {
    format!(
        "{{\"ok\":true,\"root\":\"{}\",\"docs\":{},\"bytes\":{},\"trigrams\":{},\"terms\":{},\"skipped\":{},\"elapsed_ms\":{}}}\n",
        json_escape_strict(&s.root),
        s.docs,
        s.bytes,
        s.trigrams,
        s.terms,
        s.skipped,
        s.elapsed_ms,
    )
}

pub fn format_hits_json(q: &str, mode: &str, query_us: u64, hits: &[IndexHit]) -> String {
    let mut out = format!(
        "{{\"ok\":true,\"query\":\"{}\",\"mode\":\"{}\",\"query_us\":{},\"hits\":[",
        json_escape_strict(q),
        json_escape_strict(mode),
        query_us,
    );
    for (i, h) in hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"path\":\"{}\",\"line\":{},\"score\":{:.3},\"snippet\":\"{}\"}}",
            json_escape_strict(&h.path),
            h.line,
            h.score,
            json_escape_strict(&h.snippet),
        ));
    }
    out.push_str("]}\n");
    out
}

pub fn format_hits_text(q: &str, mode: &str, query_us: u64, hits: &[IndexHit]) -> String {
    if hits.is_empty() {
        return format!("search_index('{}', {}, {}us): 0 hits", q, mode, query_us);
    }
    let mut out = format!(
        "search_index('{}', {}, {} hits in {}us):\n",
        q,
        mode,
        hits.len(),
        query_us
    );
    for (i, h) in hits.iter().enumerate() {
        out.push_str(&format!(
            "{}. {}:{} (score={:.2}) {}\n",
            i + 1,
            h.path,
            h.line,
            h.score,
            h.snippet
        ));
    }
    out
}
