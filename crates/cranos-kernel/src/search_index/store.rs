use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_boot_s3_search_hotpath::DocIndexScratch;
use cranos_runtime::kernel_cranpose_clip_search_hotpath::is_probably_binary_fast;

use crate::cpu;
use crate::sync::SpinMutex;

pub(super) struct IndexedDoc {
    pub(super) path: String,
    pub(super) text: String,
    pub(super) tok_count: u32,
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

pub(super) struct RamSearchIndex {
    pub(super) root: String,
    pub(super) docs: Vec<IndexedDoc>,
    pub(super) total_bytes: usize,
    pub(super) total_tokens: u64,
    pub(super) skipped: usize,
    pub(super) elapsed_ms: u64,
    // Lowercased ASCII 3-gram `(b0<<16)|(b1<<8)|b2` -> sorted unique `doc_id`s.
    pub(super) trigrams: BTreeMap<u32, Vec<u32>>,
    // Lowercased identifier/word -> `(doc_id, term_freq)` postings (sorted by `doc_id`).
    pub(super) terms: BTreeMap<String, Vec<(u32, u16)>>,
}

impl RamSearchIndex {
    pub(super) fn snapshot_stats(&self) -> IndexStats {
        IndexStats {
            root: self.root.clone(),
            docs: self.docs.len(),
            bytes: self.total_bytes,
            trigrams: self.trigrams.len(),
            terms: self.terms.len(),
            skipped: self.skipped,
            elapsed_ms: self.elapsed_ms,
        }
    }
}

pub(super) static INDEX: SpinMutex<Option<RamSearchIndex>> = SpinMutex::new(None);

fn is_probably_binary(bytes: &[u8]) -> bool {
    is_probably_binary_fast(bytes)
}

fn index_doc(idx: &mut RamSearchIndex, scratch: &mut DocIndexScratch, path: String, text: String) {
    let doc_id = idx.docs.len() as u32;
    idx.total_bytes += text.len();

    // 1. Unique ASCII trigrams for fast exact substring prefiltering (reused scratch Vec).
    for &t in scratch.extract_trigrams(&text) {
        idx.trigrams.entry(t).or_default().push(doc_id);
    }

    // 2. Term frequencies for Okapi BM25 ranking (reused flat buffers; zero per-token String
    //    allocations for already-known vocabulary terms).
    let tok_count = scratch.extract_terms(&text, |term, tf| {
        if let Some(postings) = idx.terms.get_mut(term) {
            postings.push((doc_id, tf));
        } else {
            idx.terms.insert(String::from(term), vec![(doc_id, tf)]);
        }
    });

    idx.total_tokens += tok_count as u64;
    idx.docs.push(IndexedDoc {
        path,
        text,
        tok_count,
    });
}

pub(super) fn new_index(root_norm: &str) -> RamSearchIndex {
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

pub(super) fn install_index(mut idx: RamSearchIndex, t0: u64) -> IndexStats {
    idx.elapsed_ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
    let stats = idx.snapshot_stats();
    *INDEX.lock() = Some(idx);
    stats
}

pub(super) fn ingest_file_bytes(
    idx: &mut RamSearchIndex,
    scratch: &mut DocIndexScratch,
    child: String,
    raw: Vec<u8>,
    max_bytes: usize,
) {
    if is_probably_binary(&raw) {
        idx.skipped += 1;
        return;
    }
    match String::from_utf8(raw) {
        Ok(text) if idx.total_bytes + text.len() <= max_bytes => {
            index_doc(idx, scratch, child, text);
        }
        _ => idx.skipped += 1,
    }
}

/// Returns current RAM index summary metrics, if built.
pub fn stats() -> Option<IndexStats> {
    INDEX.lock().as_ref().map(RamSearchIndex::snapshot_stats)
}
