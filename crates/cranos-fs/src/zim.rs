//! Pure-safe `#![no_std]` OpenZIM (v5 / v6.0 / v6.1) offline archive reader over [`ZimReader`].
//!
//! Supports 64-bit >100 GiB archives, pure-Rust Zstd (`comp=5`) and XZ/LZMA2 (`comp=4`)
//! cluster decompression with a bounded 2-slot LRU cache, uncompressed blob streaming,
//! `O(log N)` URL and title binary search, redirect resolution, and HTML-to-Markdown
//! article windowing.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::borrow_or_decode_utf8_lossy;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::zim_dir_entry_redirect_target;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ZimClusterSpanError, parse_zim_cluster_header, validate_zim_cluster_span, visit_zim_mime_list,
    write_prefixed_debug_err_into, write_zim_cluster_too_large_into,
    write_zim_unsupported_comp_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    decode_trimmed_utf8_lossy_into, write_zim_article_not_found_into,
    write_zim_unsupported_version_into,
};
use cranos_runtime::kernel_zim_config_hotpath::ZimQueryScratch;
use cranos_runtime::zim_core::{
    self, DirEntryKind, HtmlMarkdownScratch, MAX_DIR_ENTRY_READ, ZimHeader, ZimHeaderError, le32,
    le64,
};

const MAX_COMPRESSED_CLUSTER: usize = 16 * 1024 * 1024;
const MAX_DECOMPRESSED_CLUSTER: usize = 32 * 1024 * 1024;
const CLUSTER_CACHE_SLOTS: usize = 2;
const MAX_REDIRECT_HOPS: usize = 8;

/// Random-access reader backing an open `.zim` archive.
pub trait ZimReader {
    /// Returns the total byte length of the archive.
    fn size(&self) -> u64;

    /// Reads exactly `dst.len()` bytes starting at `offset` into `dst`.
    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), String>;
}

/// Borrowed byte slice implementing [`ZimReader`] for tests and embedded archives.
pub struct SliceZimReader<'a>(pub &'a [u8]);

impl ZimReader for SliceZimReader<'_> {
    fn size(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        let start = usize::try_from(offset).map_err(|_| String::from("ZIM offset overflow"))?;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| String::from("ZIM length overflow"))?;
        if end > self.0.len() {
            return Err(String::from("unexpected EOF in ZIM slice"));
        }
        dst.copy_from_slice(&self.0[start..end]);
        Ok(())
    }
}

/// Summary metadata discovered from an OpenZIM archive header and `M/*` entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZimArchiveInfo {
    /// Mounted filesystem path to the `.zim` file.
    pub path: String,
    /// Base filename.
    pub filename: String,
    /// Total file size in bytes.
    pub size_bytes: u64,
    /// OpenZIM major format version (`5` or `6`).
    pub major: u16,
    /// OpenZIM minor format version.
    pub minor: u16,
    /// Total directory entries in the URL pointer table.
    pub article_count: u32,
    /// Total clusters in the cluster pointer table.
    pub cluster_count: u32,
    /// Archive display title (`M/Title` or filename fallback).
    pub title: String,
    /// Archive publication date (`M/Date`).
    pub date: String,
    /// Archive ISO language code (`M/Language`).
    pub language: String,
    /// Archive description (`M/Description`).
    pub description: String,
    /// Whether `X/title/xapian` uncompressed blob is present.
    pub has_title_xapian: bool,
    /// Whether `X/fulltext/xapian` uncompressed blob is present.
    pub has_fulltext_xapian: bool,
    /// Whether `X/listing/titleOrdered/v1` index blob is present.
    pub has_title_listing_v1: bool,
}

/// One search match returned from a `.zim` archive.
#[derive(Clone, Debug)]
pub struct ZimSearchHit {
    /// Archive filename.
    pub archive: String,
    /// Namespace-prefixed entry path (e.g. `C/Rust`).
    pub path: String,
    /// Display title.
    pub title: String,
    /// Relevance score.
    pub score: f32,
    /// Ranking source tag (`"exact"`, `"prefix"`, `"xapian-title"`, `"xapian-full"`).
    pub source: &'static str,
}

/// Decoded article content or raw blob bytes read from a `.zim` archive.
pub struct ZimArticle {
    /// Archive filename.
    pub archive: String,
    /// Resolved namespace-prefixed entry path.
    pub path: String,
    /// Entry display title.
    pub title: String,
    /// MIME type string.
    pub mime: String,
    /// Total decoded character count (or raw byte count when `raw == true`).
    pub total_chars: usize,
    /// Starting character offset of `content`.
    pub offset: usize,
    /// Rendered Markdown/text window (empty when `raw == true`).
    pub content: String,
    /// Raw blob payload bytes (populated only when `raw == true`).
    pub raw_bytes: Vec<u8>,
}

struct CachedCluster {
    cluster_idx: u32,
    extended: bool,
    data: Vec<u8>,
}

/// Open, cached OpenZIM archive reader over any [`ZimReader`] backend.
pub struct ZimArchive<R> {
    /// Full filesystem path recorded when opening.
    pub path: String,
    /// Base archive filename.
    pub filename: String,
    /// Underlying random-access reader.
    pub file: R,
    /// Parsed 80-byte OpenZIM header.
    pub hdr: ZimHeader,
    /// Decoded MIME type table.
    pub mimes: Vec<String>,
    /// Primary content namespace (`'A'` for v5, `'C'` for v6.1+).
    pub content_ns: char,
    /// `(file_off, byte_len)` of `X/listing/titleOrdered/v1`, when present.
    pub title_listing_blob: Option<(u64, u64)>,
    /// `(file_off, byte_len)` of `X/title/xapian`, when present.
    pub title_xapian_loc: Option<(u64, u64)>,
    /// `(file_off, byte_len)` of `X/fulltext/xapian`, when present.
    pub fulltext_xapian_loc: Option<(u64, u64)>,
    cluster_cache: Vec<CachedCluster>,
    comp_scratch: Vec<u8>,
    blob_scratch: Vec<u8>,
    html_scratch: String,
    text_scratch: String,
    slug_scratch: String,
    query_scratch: ZimQueryScratch,
    md_scratch: HtmlMarkdownScratch,
}

/// Parses an 80-byte OpenZIM header, returning a formatted error string on magic/version failure.
pub fn parse_header(b: &[u8; 80]) -> Result<ZimHeader, String> {
    zim_core::parse_header(b).map_err(|e| match e {
        ZimHeaderError::BadMagic => String::from("bad ZIM magic"),
        ZimHeaderError::UnsupportedVersion { major, minor } => {
            let mut msg = String::with_capacity(32);
            write_zim_unsupported_version_into(&mut msg, major, minor);
            msg
        }
    })
}

/// Decompresses a Zstd (`comp=5`) cluster payload into `out`, bounded by `max_out`.
pub fn decompress_zstd_into(src: &[u8], max_out: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    let max_hint = max_out.min(2 * 1024 * 1024);
    let cap_hint = src.len().saturating_mul(3).max(16384).min(max_hint);
    if out.capacity() < cap_hint {
        out.reserve(cap_hint);
    }
    let mut dec = ruzstd::decoding::FrameDecoder::new();
    let mut cursor = src;
    dec.reset(&mut cursor).map_err(|e| {
        let mut msg = String::with_capacity(48);
        write_prefixed_debug_err_into("zstd reset: ", &e, &mut msg);
        msg
    })?;
    let mut tmp = [0u8; 16384];
    while !dec.is_finished() || dec.can_collect() > 0 {
        if dec.can_collect() == 0 && !dec.is_finished() {
            dec.decode_blocks(
                &mut cursor,
                ruzstd::decoding::BlockDecodingStrategy::UptoBytes(65536),
            )
            .map_err(|e| {
                let mut msg = String::with_capacity(48);
                write_prefixed_debug_err_into("zstd decode: ", &e, &mut msg);
                msg
            })?;
        }
        let avail = dec.can_collect();
        if avail == 0 {
            if dec.is_finished() {
                break;
            }
            continue;
        }
        let want = avail.min(tmp.len());
        let got = ruzstd::io_nostd::Read::read(&mut dec, &mut tmp[..want]).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_prefixed_debug_err_into("zstd read: ", &e, &mut msg);
            msg
        })?;
        if got == 0 {
            break;
        }
        if out.len() + got > max_out {
            return Err(String::from("zstd cluster exceeds 32 MiB limit"));
        }
        out.extend_from_slice(&tmp[..got]);
    }
    Ok(())
}

/// Decompresses an XZ/LZMA2 (`comp=4`) cluster payload into `out`, bounded by `max_out`.
pub fn decompress_xz_into(src: &[u8], max_out: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    let max_hint = max_out.min(2 * 1024 * 1024);
    let cap_hint = src.len().saturating_mul(3).max(16384).min(max_hint);
    if out.capacity() < cap_hint {
        out.reserve(cap_hint);
    }
    let mut reader = lzma_rust2::XzReader::new(src, false);
    let mut tmp = [0u8; 16384];
    loop {
        let got = lzma_rust2::Read::read(&mut reader, &mut tmp).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_prefixed_debug_err_into("xz decode: ", &e, &mut msg);
            msg
        })?;
        if got == 0 {
            break;
        }
        if out.len() + got > max_out {
            return Err(String::from("xz cluster exceeds 32 MiB limit"));
        }
        out.extend_from_slice(&tmp[..got]);
    }
    Ok(())
}

#[inline]
fn slice_cluster_blob(data: &[u8], extended: bool, blob_idx: u32) -> Result<&[u8], String> {
    zim_core::slice_cluster_blob(data, extended, blob_idx).map_err(String::from)
}

impl<R: ZimReader> ZimArchive<R> {
    /// Opens an OpenZIM archive from `file`, parsing its header, MIME list, and `X/*` index blobs.
    pub fn open(mut file: R, path: &str, filename: &str) -> Result<Self, String> {
        if file.size() < 80 {
            return Err(String::from("file too small for ZIM"));
        }
        let mut raw_hdr = [0u8; 80];
        file.read_exact_at(0, &mut raw_hdr)?;
        let hdr = parse_header(&raw_hdr)?;

        let mime_cap = hdr.url_ptr_pos.saturating_sub(hdr.mime_list_pos).min(65536) as usize;
        let mut mime_stack = [0u8; 2048];
        let mut mime_heap = Vec::new();
        let mime_buf: &mut [u8] = if mime_cap <= mime_stack.len() {
            &mut mime_stack[..mime_cap]
        } else {
            mime_heap.resize(mime_cap, 0);
            &mut mime_heap
        };
        if mime_cap > 0 {
            file.read_exact_at(hdr.mime_list_pos, mime_buf)?;
        }
        let mut mimes = Vec::with_capacity(16);
        visit_zim_mime_list(mime_buf, 1024, |mime| mimes.push(String::from(mime)));

        let content_ns = zim_core::content_ns(hdr.major, hdr.minor);
        let mut zim = Self {
            path: String::from(path),
            filename: String::from(filename),
            file,
            hdr,
            mimes,
            content_ns,
            title_listing_blob: None,
            title_xapian_loc: None,
            fulltext_xapian_loc: None,
            cluster_cache: Vec::with_capacity(CLUSTER_CACHE_SLOTS),
            comp_scratch: Vec::new(),
            blob_scratch: Vec::new(),
            html_scratch: String::new(),
            text_scratch: String::new(),
            slug_scratch: String::new(),
            query_scratch: ZimQueryScratch::new(),
            md_scratch: HtmlMarkdownScratch::new(),
        };
        zim.title_listing_blob = zim.find_uncompressed_blob('X', "listing/titleOrdered/v1");
        zim.title_xapian_loc = zim.find_uncompressed_blob('X', "title/xapian");
        zim.fulltext_xapian_loc = zim.find_uncompressed_blob('X', "fulltext/xapian");
        Ok(zim)
    }

    fn read_url_ptr(&mut self, idx: u32) -> Result<u64, String> {
        if idx >= self.hdr.article_count {
            return Err(String::from("url pointer index out of range"));
        }
        let off = self
            .hdr
            .url_ptr_pos
            .checked_add((idx as u64) * 8)
            .ok_or_else(|| String::from("url pointer offset overflow"))?;
        let mut b = [0u8; 8];
        self.file.read_exact_at(off, &mut b)?;
        Ok(le64(&b, 0))
    }

    fn read_title_ptr(&mut self, idx: u32) -> Result<u32, String> {
        if let Some((boff, blen)) = self.title_listing_blob {
            let off = (idx as u64) * 4;
            if off + 4 > blen {
                return Err(String::from("title listing index out of range"));
            }
            let pos = boff
                .checked_add(off)
                .ok_or_else(|| String::from("title listing offset overflow"))?;
            let mut b = [0u8; 4];
            self.file.read_exact_at(pos, &mut b)?;
            return Ok(le32(&b, 0));
        }
        if idx >= self.hdr.article_count {
            return Err(String::from("title pointer index out of range"));
        }
        let pos = self
            .hdr
            .title_ptr_pos
            .checked_add((idx as u64) * 4)
            .ok_or_else(|| String::from("title pointer offset overflow"))?;
        let mut b = [0u8; 4];
        self.file.read_exact_at(pos, &mut b)?;
        Ok(le32(&b, 0))
    }

    fn title_entry_count(&self) -> u32 {
        if let Some((_, blen)) = self.title_listing_blob {
            (blen / 4).min(u32::MAX as u64) as u32
        } else {
            self.hdr.article_count
        }
    }

    /// Reads the raw directory entry bytes for URL index `url_idx` into `raw`.
    pub fn read_entry_raw(
        &mut self,
        url_idx: u32,
        raw: &mut [u8; MAX_DIR_ENTRY_READ],
    ) -> Result<usize, String> {
        let ep = self.read_url_ptr(url_idx)?;
        let fsize = self.file.size();
        if fsize.saturating_sub(ep) < 12 {
            return Err(String::from("directory entry past EOF"));
        }
        let want = (fsize - ep).min(MAX_DIR_ENTRY_READ as u64) as usize;
        self.file.read_exact_at(ep, &mut raw[..want])?;
        if zim_core::le16(raw, 0) != 0xFFFF && want < 16 {
            return Err(String::from("short content directory entry"));
        }
        Ok(want)
    }

    fn read_cluster_offset(&mut self, cluster_idx: u32) -> Result<u64, String> {
        if cluster_idx >= self.hdr.cluster_count {
            return Err(String::from("cluster index out of range"));
        }
        let pos = self
            .hdr
            .cluster_ptr_pos
            .checked_add((cluster_idx as u64) * 8)
            .ok_or_else(|| String::from("cluster pointer offset overflow"))?;
        let mut b = [0u8; 8];
        self.file.read_exact_at(pos, &mut b)?;
        Ok(le64(&b, 0))
    }

    fn cluster_file_span(&mut self, cluster_idx: u32) -> Result<(u64, u64), String> {
        let start = self.read_cluster_offset(cluster_idx)?;
        let next_idx = cluster_idx
            .checked_add(1)
            .ok_or_else(|| String::from("cluster index overflow"))?;
        let end = if next_idx < self.hdr.cluster_count {
            self.read_cluster_offset(next_idx)?
        } else if self.hdr.checksum_pos > start {
            self.hdr.checksum_pos
        } else {
            self.file.size()
        };
        if end < start {
            return Err(String::from("inverted cluster span"));
        }
        Ok((start, end - start))
    }

    fn uncompressed_blob_location(
        &mut self,
        cluster_idx: u32,
        blob_idx: u32,
    ) -> Option<(u64, u64)> {
        let co = self.read_cluster_offset(cluster_idx).ok()?;
        let mut info = [0u8; 1];
        self.file.read_exact_at(co, &mut info).ok()?;
        let comp = info[0] & 0x0F;
        if comp != 0 && comp != 1 {
            return None;
        }
        let extended = (info[0] & 0x10) != 0;
        let step = if extended { 8u64 } else { 4u64 };
        let table_off = co
            .checked_add(1)?
            .checked_add((blob_idx as u64).checked_mul(step)?)?;
        let (rel_off, len) = if extended {
            let mut ob = [0u8; 16];
            self.file.read_exact_at(table_off, &mut ob).ok()?;
            zim_core::parse_blob_span_pair(&ob, true)?
        } else {
            let mut ob = [0u8; 8];
            self.file.read_exact_at(table_off, &mut ob).ok()?;
            zim_core::parse_blob_span_pair(&ob, false)?
        };
        let abs_off = co.checked_add(1)?.checked_add(rel_off)?;
        Some((abs_off, len))
    }

    fn find_uncompressed_blob(&mut self, ns: char, url: &str) -> Option<(u64, u64)> {
        let idx = self.find_url_exact(ns, url)?;
        let mut raw = [0u8; MAX_DIR_ENTRY_READ];
        let len = self.read_entry_raw(idx, &mut raw).ok()?;
        let e = zim_core::parse_dir_entry(&raw[..len]).ok()?;
        let DirEntryKind::Content { cluster, blob, .. } = e.kind else {
            return None;
        };
        self.uncompressed_blob_location(cluster, blob)
    }

    fn find_url_exact(&mut self, ns_want: char, url_want: &str) -> Option<u32> {
        let mut raw = [0u8; MAX_DIR_ENTRY_READ];
        self.find_url_exact_with_buf(ns_want, url_want, &mut raw)
    }

    /// Binary-searches the URL pointer table for `(ns_want, url_want)`.
    pub fn find_url_exact_with_buf(
        &mut self,
        ns_want: char,
        url_want: &str,
        raw: &mut [u8; MAX_DIR_ENTRY_READ],
    ) -> Option<u32> {
        let count = self.hdr.article_count;
        zim_core::find_url_exact_with(count, ns_want, url_want, raw, |mid, buf| {
            self.read_entry_raw(mid, buf)
        })
    }

    fn load_cluster_into_cache(
        &mut self,
        cluster_idx: u32,
        comp: u8,
        extended: bool,
        span: u64,
        co: u64,
    ) -> Result<usize, String> {
        let comp_len =
            validate_zim_cluster_span(co, co.saturating_add(span), MAX_COMPRESSED_CLUSTER)
                .map_err(|err| match err {
                    ZimClusterSpanError::Empty | ZimClusterSpanError::Inverted => {
                        String::from("empty ZIM cluster")
                    }
                    ZimClusterSpanError::TooLarge(len) => {
                        let mut msg = String::with_capacity(48);
                        write_zim_cluster_too_large_into(len, &mut msg);
                        msg
                    }
                })?;
        self.comp_scratch.resize(comp_len, 0);
        self.file.read_exact_at(co + 1, &mut self.comp_scratch)?;

        let mut decomp = if self.cluster_cache.len() >= CLUSTER_CACHE_SLOTS {
            self.cluster_cache.remove(0).data
        } else {
            Vec::new()
        };
        match comp {
            5 => decompress_zstd_into(&self.comp_scratch, MAX_DECOMPRESSED_CLUSTER, &mut decomp)?,
            4 => decompress_xz_into(&self.comp_scratch, MAX_DECOMPRESSED_CLUSTER, &mut decomp)?,
            other => {
                let mut msg = String::with_capacity(40);
                write_zim_unsupported_comp_into(other, &mut msg);
                return Err(msg);
            }
        }
        self.cluster_cache.push(CachedCluster {
            cluster_idx,
            extended,
            data: decomp,
        });
        Ok(self.cluster_cache.len() - 1)
    }

    fn prepare_blob(
        &mut self,
        cluster_idx: u32,
        blob_idx: u32,
        max_bytes: usize,
    ) -> Result<Option<usize>, String> {
        if let Some(pos) = self
            .cluster_cache
            .iter()
            .position(|c| c.cluster_idx == cluster_idx)
        {
            if pos + 1 < self.cluster_cache.len() {
                self.cluster_cache[pos..].rotate_left(1);
            }
            return Ok(Some(self.cluster_cache.len() - 1));
        }

        let (co, span) = self.cluster_file_span(cluster_idx)?;
        if span == 0 {
            return Err(String::from("empty ZIM cluster"));
        }
        let mut info = [0u8; 1];
        self.file.read_exact_at(co, &mut info)?;
        let header = parse_zim_cluster_header(info[0]).map_err(|other| {
            let mut msg = String::with_capacity(40);
            write_zim_unsupported_comp_into(other, &mut msg);
            msg
        })?;
        let comp = header.comp;
        let extended = header.extended;

        if comp == 0 || comp == 1 {
            let (boff, blen) = self
                .uncompressed_blob_location(cluster_idx, blob_idx)
                .ok_or_else(|| String::from("bad uncompressed blob offsets"))?;
            let take = (blen as usize).min(max_bytes);
            self.blob_scratch.clear();
            self.blob_scratch.resize(take, 0);
            self.file.read_exact_at(boff, &mut self.blob_scratch)?;
            return Ok(None);
        }

        let idx = self.load_cluster_into_cache(cluster_idx, comp, extended, span, co)?;
        Ok(Some(idx))
    }

    fn read_blob(
        &mut self,
        cluster_idx: u32,
        blob_idx: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        match self.prepare_blob(cluster_idx, blob_idx, max_bytes)? {
            Some(cache_idx) => {
                let c = &self.cluster_cache[cache_idx];
                let sl = slice_cluster_blob(&c.data, c.extended, blob_idx)?;
                let take = sl.len().min(max_bytes);
                Ok(sl[..take].to_vec())
            }
            None => Ok(core::mem::take(&mut self.blob_scratch)),
        }
    }

    fn read_meta(&mut self, key: &str) -> String {
        let Some(idx) = self.find_url_exact('M', key) else {
            return String::new();
        };
        let mut raw = [0u8; MAX_DIR_ENTRY_READ];
        let Ok(len) = self.read_entry_raw(idx, &mut raw) else {
            return String::new();
        };
        let Ok(e) = zim_core::parse_dir_entry(&raw[..len]) else {
            return String::new();
        };
        let DirEntryKind::Content { cluster, blob, .. } = e.kind else {
            return String::new();
        };
        let Ok(prepared) = self.prepare_blob(cluster, blob, 512) else {
            return String::new();
        };
        let slice = match prepared {
            Some(cache_idx) => {
                let c = &self.cluster_cache[cache_idx];
                let Ok(sl) = slice_cluster_blob(&c.data, c.extended, blob) else {
                    return String::new();
                };
                &sl[..sl.len().min(512)]
            }
            None => self.blob_scratch.as_slice(),
        };
        let mut out = String::with_capacity(slice.len());
        decode_trimmed_utf8_lossy_into(slice, &mut out);
        out
    }

    /// Reads `M/*` metadata entries and returns a complete [`ZimArchiveInfo`] summary.
    pub fn info(&mut self) -> ZimArchiveInfo {
        let title = self.read_meta("Title");
        let date = self.read_meta("Date");
        let language = self.read_meta("Language");
        let description = self.read_meta("Description");
        ZimArchiveInfo {
            path: self.path.clone(),
            filename: self.filename.clone(),
            size_bytes: self.file.size(),
            major: self.hdr.major,
            minor: self.hdr.minor,
            article_count: self.hdr.article_count,
            cluster_count: self.hdr.cluster_count,
            title: if title.is_empty() {
                self.filename.clone()
            } else {
                title
            },
            date,
            language,
            description,
            has_title_xapian: self.title_xapian_loc.is_some(),
            has_fulltext_xapian: self.fulltext_xapian_loc.is_some(),
            has_title_listing_v1: self.title_listing_blob.is_some(),
        }
    }

    fn resolve_entry_raw<'a>(
        &mut self,
        mut idx: u32,
        raw: &'a mut [u8; MAX_DIR_ENTRY_READ],
    ) -> Result<zim_core::DirEntryRef<'a>, String> {
        for _ in 0..MAX_REDIRECT_HOPS {
            let len = self.read_entry_raw(idx, raw)?;
            if let Some(target_idx) =
                zim_dir_entry_redirect_target(&raw[..len]).map_err(String::from)?
            {
                idx = target_idx;
            } else {
                return zim_core::parse_dir_entry(&raw[..len]).map_err(String::from);
            }
        }
        Err(String::from("ZIM redirect loop"))
    }

    /// Performs exact-slug and `O(log N)` binary-search title-prefix lookup into `hits`.
    pub fn search_title_prefix_into(
        &mut self,
        query: &str,
        limit: usize,
        hits: &mut Vec<ZimSearchHit>,
    ) {
        let q = query.trim();
        if q.is_empty() || limit == 0 {
            return;
        }
        let mut query_scratch = core::mem::take(&mut self.query_scratch);
        let qv = query_scratch.prepare(q);
        let q_lower = qv.lower();
        let variants = qv.variants();

        let has_v1 = self.title_listing_blob.is_some();
        let total = self.title_entry_count();
        let cns = self.content_ns;
        let base_len = hits.len();
        let target_len = base_len.saturating_add(limit);
        hits.reserve(limit);
        let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
        let mut slug_buf = core::mem::take(&mut self.slug_scratch);

        for &v in variants {
            if hits.len() >= target_len {
                break;
            }
            let slug: &str = if v.as_bytes().contains(&b' ') {
                zim_core::replace_spaces_into(v, &mut slug_buf);
                &slug_buf
            } else {
                v
            };
            if let Some(uidx) = self.find_url_exact_with_buf(cns, slug, &mut raw_buf)
                && let Ok(len) = self.read_entry_raw(uidx, &mut raw_buf)
                && let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len])
                && !hits[base_len..]
                    .iter()
                    .any(|h| zim_core::path_matches_ns_url(&h.path, e.ns, e.url))
            {
                let mut fp = String::with_capacity(2 + e.url.len());
                zim_core::format_ns_path_into(&mut fp, e.ns, e.url);
                let dt = e.display_title();
                let mut title = String::with_capacity(dt.len());
                zim_core::push_utf8_lossy(&mut title, dt);
                hits.push(ZimSearchHit {
                    archive: self.filename.clone(),
                    path: fp,
                    title,
                    score: 200.0,
                    source: "exact",
                });
            }
        }
        self.slug_scratch = slug_buf;

        let search_count = if has_v1 { 1 } else { variants.len() };
        for &v in &variants[..search_count] {
            if hits.len() >= target_len {
                break;
            }
            let target = if has_v1 { q_lower } else { v };
            let mut lo = 0u32;
            let mut hi = total;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let Ok(uidx) = self.read_title_ptr(mid) else {
                    break;
                };
                let Ok(len) = self.read_entry_raw(uidx, &mut raw_buf) else {
                    break;
                };
                let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len]) else {
                    break;
                };
                let ord = if has_v1 {
                    zim_core::cmp_lossy_ascii_lowercase(e.display_title(), target.as_bytes())
                } else {
                    zim_core::cmp_lossy_ns_bytes(e.ns, e.display_title(), cns, target)
                };
                if ord == core::cmp::Ordering::Less {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let scan_end = lo
                .saturating_add((limit * 4).clamp(24, 64) as u32)
                .min(total);
            for i in lo..scan_end {
                if hits.len() >= target_len {
                    break;
                }
                let Ok(uidx) = self.read_title_ptr(i) else {
                    break;
                };
                let Ok(len) = self.read_entry_raw(uidx, &mut raw_buf) else {
                    continue;
                };
                let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len]) else {
                    continue;
                };
                if !has_v1 && e.ns != cns {
                    break;
                }
                let dt = e.display_title();
                if !zim_core::starts_with_ascii_lowercase(dt, q_lower.as_bytes()) {
                    if i > lo + 4 {
                        break;
                    }
                    continue;
                }
                if hits[base_len..]
                    .iter()
                    .any(|h| zim_core::path_matches_ns_url(&h.path, e.ns, e.url))
                {
                    continue;
                }
                let sc = if zim_core::eq_ascii_lowercase(dt, q_lower.as_bytes()) {
                    190.0
                } else {
                    150.0
                };
                let mut fp = String::with_capacity(2 + e.url.len());
                zim_core::format_ns_path_into(&mut fp, e.ns, e.url);
                let mut title = String::with_capacity(dt.len());
                zim_core::push_utf8_lossy(&mut title, dt);
                hits.push(ZimSearchHit {
                    archive: self.filename.clone(),
                    path: fp,
                    title,
                    score: sc,
                    source: "prefix",
                });
            }
        }
        self.query_scratch = query_scratch;
        hits.truncate(target_len);
    }

    /// Enriches raw `(path, score)` hits from an external fulltext/title index with archive titles.
    pub fn append_indexed_hits_into(
        &mut self,
        raw_hits: Vec<(String, f32)>,
        src_tag: &'static str,
        limit: usize,
        dedup_from: Option<usize>,
        out: &mut Vec<ZimSearchHit>,
    ) {
        let target_len = dedup_from.unwrap_or(out.len()).saturating_add(limit);
        out.reserve(raw_hits.len().min(target_len.saturating_sub(out.len())));
        let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
        for (path, score) in raw_hits {
            if out.len() >= target_len {
                break;
            }
            let (ns, url) = zim_core::split_ns_path(&path, self.content_ns);
            if let Some(start) = dedup_from
                && out[start..]
                    .iter()
                    .any(|o| zim_core::path_matches_ns_url(&o.path, ns, url.as_bytes()))
            {
                continue;
            }
            let title = if let Some(u) = self.find_url_exact_with_buf(ns, url, &mut raw_buf)
                && let Ok(len) = self.read_entry_raw(u, &mut raw_buf)
                && let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len])
            {
                let dt = e.display_title();
                let mut t = String::with_capacity(dt.len());
                zim_core::push_utf8_lossy(&mut t, dt);
                t
            } else {
                String::from(url)
            };
            let already_norm = path.len() == 2 + url.len()
                && path.as_bytes()[0] == ns as u8
                && path.as_bytes()[1] == b'/';
            let norm_path = if already_norm {
                path
            } else {
                let mut norm = String::with_capacity(2 + url.len());
                norm.push(ns);
                norm.push('/');
                norm.push_str(url);
                norm
            };
            out.push(ZimSearchHit {
                archive: self.filename.clone(),
                path: norm_path,
                title,
                score,
                source: src_tag,
            });
        }
    }

    /// Reads an article or raw asset from `raw_path`, following redirects and rendering HTML to Markdown.
    pub fn read_article(
        &mut self,
        raw_path: &str,
        max_chars: usize,
        offset: usize,
        raw: bool,
    ) -> Result<ZimArticle, String> {
        let trimmed = raw_path.trim().trim_start_matches('/');
        let (ns, url) = zim_core::split_ns_path(trimmed, self.content_ns);
        let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
        let idx = self
            .find_url_exact_with_buf(ns, url, &mut raw_buf)
            .or_else(|| {
                if url.as_bytes().contains(&b' ') {
                    let mut slug_buf = core::mem::take(&mut self.slug_scratch);
                    zim_core::replace_spaces_into(url, &mut slug_buf);
                    let found = self.find_url_exact_with_buf(ns, &slug_buf, &mut raw_buf);
                    self.slug_scratch = slug_buf;
                    found
                } else {
                    None
                }
            })
            .or_else(|| {
                let alt = if ns == 'A' { 'C' } else { 'A' };
                self.find_url_exact_with_buf(alt, url, &mut raw_buf)
            })
            .ok_or_else(|| {
                let mut msg = String::new();
                write_zim_article_not_found_into(&mut msg, raw_path, &self.filename);
                msg
            })?;
        let (entry_path, entry_title, mime, cluster, blob) = {
            let entry = self.resolve_entry_raw(idx, &mut raw_buf)?;
            let DirEntryKind::Content {
                mime,
                cluster,
                blob,
            } = entry.kind
            else {
                return Err(String::from("unresolved redirect"));
            };
            let mut fp = String::with_capacity(2 + entry.url.len());
            zim_core::format_ns_path_into(&mut fp, entry.ns, entry.url);
            let dt = entry.display_title();
            let mut title = String::with_capacity(dt.len());
            zim_core::push_utf8_lossy(&mut title, dt);
            (fp, title, mime, cluster, blob)
        };
        let cap = if raw { 2 * 1024 * 1024 } else { 1024 * 1024 };
        if raw {
            let bytes = self.read_blob(cluster, blob, cap)?;
            let mime_str = self
                .mimes
                .get(mime as usize)
                .cloned()
                .unwrap_or_else(|| String::from("application/octet-stream"));
            return Ok(ZimArticle {
                archive: self.filename.clone(),
                path: entry_path,
                title: entry_title,
                mime: mime_str,
                total_chars: bytes.len(),
                offset: 0,
                content: String::new(),
                raw_bytes: bytes,
            });
        }

        let prepared = self.prepare_blob(cluster, blob, cap)?;
        let blob_slice: &[u8] = match prepared {
            Some(cache_idx) => {
                let c = &self.cluster_cache[cache_idx];
                let sl = slice_cluster_blob(&c.data, c.extended, blob)?;
                &sl[..sl.len().min(cap)]
            }
            None => self.blob_scratch.as_slice(),
        };
        let is_html = self
            .mimes
            .get(mime as usize)
            .is_some_and(|m| m.contains("html"));

        self.text_scratch.clear();
        let limit = max_chars.clamp(200, 64_000);
        let (total_chars, page) = if is_html {
            let html = borrow_or_decode_utf8_lossy(blob_slice, &mut self.html_scratch);
            zim_core::html_to_markdown_into(
                html,
                256 * 1024,
                &mut self.md_scratch,
                &mut self.text_scratch,
            );
            zim_core::slice_chars_window(&self.text_scratch, offset, limit)
        } else {
            zim_core::push_utf8_lossy(&mut self.text_scratch, blob_slice);
            zim_core::slice_chars_window(&self.text_scratch, offset, limit)
        };
        let mime_str = self
            .mimes
            .get(mime as usize)
            .cloned()
            .unwrap_or_else(|| String::from("application/octet-stream"));

        Ok(ZimArticle {
            archive: self.filename.clone(),
            path: entry_path,
            title: entry_title,
            mime: mime_str,
            total_chars,
            offset,
            content: page,
            raw_bytes: Vec::new(),
        })
    }
}
