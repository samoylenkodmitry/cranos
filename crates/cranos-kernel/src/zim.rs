//! Pure-Rust bare-metal Kiwix OpenZIM (v5 / v6.0 / v6.1) offline archive reader.
//!
//! Auto-discovers `.zim` archives across mounted `ext4` (NVMe + SATA AHCI) and `ntfs`
//! partitions, handles >100 GiB 64-bit files with cached extent trees, decompresses
//! Zstd (`comp=5`) and XZ/LZMA2 (`comp=4`) clusters in pure Rust with a bounded LRU
//! cache, streams uncompressed blobs directly off disk (for multi-GB Xapian indices),
//! and combines embedded Xapian Glass B-tree search with O(log N) title binary search.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    borrow_or_decode_utf8_lossy, write_zim_ext4_dir_into, write_zim_ext4_file_into,
    write_zim_home_sub_into, write_zim_ntfs_dir_into, write_zim_ntfs_file_into,
    zim_article_json_capacity, zim_catalog_json_capacity, zim_catalog_text_capacity,
    zim_hits_json_capacity, zim_hits_text_capacity,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::zim_dir_entry_redirect_target;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    ZimClusterSpanError, parse_zim_cluster_header, validate_zim_cluster_span, visit_zim_mime_list,
    write_prefixed_debug_err_into, write_zim_cluster_too_large_into,
    write_zim_unsupported_comp_into,
};

use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, ZimCatalogJsonView, ZimHitJsonView, decode_trimmed_utf8_lossy_into,
    write_zim_article_json_into, write_zim_article_not_found_into, write_zim_catalog_json_into,
    write_zim_catalog_text_into, write_zim_hits_json_into, write_zim_hits_text_into,
    write_zim_no_match_into, write_zim_unsupported_version_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    ZimCatalogEntry, ZimQueryScratch, ZimSearchMode, is_zim_filename, resolve_zim_archive_index_by,
    select_top_zim_archives_by,
};
use cranos_runtime::zim_core::{
    self, DirEntryKind, HtmlMarkdownScratch, MAX_DIR_ENTRY_READ, ZimHeader, ZimHeaderError, le32,
    le64,
};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::ntfs;
use crate::sync::SpinMutex;
use crate::xapian::GlassIndex;

const MAX_COMPRESSED_CLUSTER: usize = 16 * 1024 * 1024;
const MAX_DECOMPRESSED_CLUSTER: usize = 32 * 1024 * 1024;
const CLUSTER_CACHE_SLOTS: usize = 2;
const MAX_REDIRECT_HOPS: usize = 8;

#[derive(Clone, Debug)]
pub struct ZimArchiveInfo {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub major: u16,
    pub minor: u16,
    pub article_count: u32,
    pub cluster_count: u32,
    pub title: String,
    pub date: String,
    pub language: String,
    pub description: String,
    pub has_title_xapian: bool,
    pub has_fulltext_xapian: bool,
    pub has_title_listing_v1: bool,
}

#[derive(Clone, Debug)]
pub struct ZimSearchHit {
    pub archive: String,
    pub path: String,
    pub title: String,
    pub score: f32,
    pub source: &'static str,
}

pub struct ZimArticle {
    pub archive: String,
    pub path: String,
    pub title: String,
    pub mime: String,
    pub total_chars: usize,
    pub offset: usize,
    pub content: String,
    pub raw_bytes: Vec<u8>,
}

enum BackingFile {
    Ext4(ext4::OpenFile),
    Exfat(crate::exfat::ExfatFile),
    Iso(crate::iso9660::IsoFile),
    Ntfs { path: String, size: u64 },
}

impl BackingFile {
    fn open(path: &str) -> Result<Self, String> {
        if path.starts_with("/exfat") {
            let f = crate::exfat::open_file(path).map_err(String::from)?;
            Ok(Self::Exfat(f))
        } else if path.starts_with("/iso") {
            let f = crate::iso9660::open_file(path).map_err(String::from)?;
            Ok(Self::Iso(f))
        } else if path.starts_with("/ntfs") {
            let (_, sz) = ntfs::read_file_range(path, 0, 1).map_err(String::from)?;
            Ok(Self::Ntfs {
                path: String::from(path),
                size: sz,
            })
        } else {
            let f = ext4::OpenFile::open(path).map_err(String::from)?;
            Ok(Self::Ext4(f))
        }
    }

    fn size(&self) -> u64 {
        match self {
            Self::Ext4(f) => f.size(),
            Self::Exfat(f) => f.size,
            Self::Iso(f) => f.size(),
            Self::Ntfs { size, .. } => *size,
        }
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        match self {
            Self::Ext4(f) => {
                let got = f.read_at(offset, dst).map_err(String::from)?;
                if got < dst.len() {
                    return Err(String::from("unexpected EOF in ext4 ZIM file"));
                }
                Ok(())
            }
            Self::Exfat(f) => {
                let got = f.read_at(offset, dst).map_err(String::from)?;
                if got < dst.len() {
                    return Err(String::from("unexpected EOF in exFAT ZIM file"));
                }
                Ok(())
            }
            Self::Iso(f) => {
                let got = f.read_at(offset, dst).map_err(String::from)?;
                if got < dst.len() {
                    return Err(String::from("unexpected EOF in ISO ZIM file"));
                }
                Ok(())
            }
            Self::Ntfs { path, .. } => {
                let mut done = 0usize;
                while done < dst.len() {
                    let want = (dst.len() - done).min(2 * 1024 * 1024);
                    let (chunk, _) = ntfs::read_file_range(path, offset + done as u64, want)
                        .map_err(String::from)?;
                    if chunk.is_empty() {
                        return Err(String::from("unexpected EOF in NTFS ZIM file"));
                    }
                    let take = chunk.len().min(dst.len() - done);
                    dst[done..done + take].copy_from_slice(&chunk[..take]);
                    done += take;
                }
                Ok(())
            }
        }
    }
}

struct CachedCluster {
    cluster_idx: u32,
    extended: bool,
    data: Vec<u8>,
}

struct OpenZim {
    path: String,
    filename: String,
    file: BackingFile,
    hdr: ZimHeader,
    mimes: Vec<String>,
    content_ns: char,
    title_listing_blob: Option<(u64, u64)>, // (file_off, byte_len) for X/listing/titleOrdered/v1
    title_xapian_loc: Option<(u64, u64)>,
    fulltext_xapian_loc: Option<(u64, u64)>,
    title_xapian: Option<GlassIndex>,
    fulltext_xapian: Option<GlassIndex>,
    cluster_cache: Vec<CachedCluster>,
    comp_scratch: Vec<u8>,
    blob_scratch: Vec<u8>,
    html_scratch: String,
    text_scratch: String,
    slug_scratch: String,
    query_scratch: ZimQueryScratch,
    md_scratch: HtmlMarkdownScratch,
}

fn parse_header(b: &[u8; 80]) -> Result<ZimHeader, String> {
    zim_core::parse_header(b).map_err(|e| match e {
        ZimHeaderError::BadMagic => String::from("bad ZIM magic"),
        ZimHeaderError::UnsupportedVersion { major, minor } => {
            let mut msg = String::with_capacity(32);
            write_zim_unsupported_version_into(&mut msg, major, minor);
            msg
        }
    })
}

fn decompress_zstd_into(src: &[u8], max_out: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    let cap_hint = src
        .len()
        .saturating_mul(3)
        .clamp(16384, max_out.min(2 * 1024 * 1024));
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

fn decompress_xz_into(src: &[u8], max_out: usize, out: &mut Vec<u8>) -> Result<(), String> {
    out.clear();
    let cap_hint = src
        .len()
        .saturating_mul(3)
        .clamp(16384, max_out.min(2 * 1024 * 1024));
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

impl OpenZim {
    fn open(path: &str, filename: &str) -> Result<Self, String> {
        let mut file = BackingFile::open(path)?;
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
            title_xapian: None,
            fulltext_xapian: None,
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

    fn read_entry_raw(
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

    fn find_url_exact_with_buf(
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

    // Prepares blob `(cluster_idx, blob_idx)` for zero-copy reading: returns `Ok(Some(cache_idx))`
    // when the blob lives in `self.cluster_cache[cache_idx]`, or `Ok(None)` when uncompressed bytes
    // were read directly into `self.blob_scratch`.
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

    fn info(&mut self) -> ZimArchiveInfo {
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

    fn search_title_prefix_into(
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

        // Direct slug check on urlPtrPos (handles "Rust (programming language)" -> "Rust_(programming_language)").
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

        // When titleOrdered/v1 is present, all variants fold to `q_lower`, so one binary search suffices.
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

    fn search_xapian_into(
        &mut self,
        query: &str,
        fulltext: bool,
        limit: usize,
        dedup_from: Option<usize>,
        out: &mut Vec<ZimSearchHit>,
    ) {
        let loc = if fulltext {
            self.fulltext_xapian_loc
        } else {
            self.title_xapian_loc
        };
        let Some((boff, blen)) = loc else {
            return;
        };
        let slot = if fulltext {
            &mut self.fulltext_xapian
        } else {
            &mut self.title_xapian
        };
        let file = &mut self.file;
        let mut reader = |off: u64, dst: &mut [u8]| file.read_exact_at(off, dst);
        if slot.is_none() {
            match GlassIndex::open(boff, blen, &mut reader) {
                Ok(idx) => *slot = Some(idx),
                Err(e) => {
                    kprintln!("[zim] Xapian open failed for {}: {}", self.filename, e);
                    return;
                }
            }
        }
        let raw_hits = match slot.as_mut() {
            Some(idx) => idx.search(query, limit, &mut reader),
            None => Vec::new(),
        };
        let src_tag = if fulltext {
            "xapian-full"
        } else {
            "xapian-title"
        };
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

    fn search_into(
        &mut self,
        query: &str,
        mode: ZimSearchMode,
        limit: usize,
        out: &mut Vec<ZimSearchHit>,
    ) {
        let lim = limit.clamp(1, 25);
        let start = out.len();
        match mode {
            ZimSearchMode::Prefix => self.search_title_prefix_into(query, lim, out),
            ZimSearchMode::Fulltext => {
                self.search_xapian_into(query, true, lim, None, out);
                if out.len() == start {
                    self.search_xapian_into(query, false, lim, None, out);
                }
                if out.len() == start {
                    self.search_title_prefix_into(query, lim, out);
                }
            }
            ZimSearchMode::Auto => {
                if self.title_xapian_loc.is_none() {
                    self.search_title_prefix_into(query, lim, out);
                    return;
                }
                // "auto" / "title": combine exact/prefix title lookup with Xapian title B-tree.
                self.search_title_prefix_into(query, lim.min(4), out);
                self.search_xapian_into(query, false, lim, Some(start), out);
                out.truncate(start + lim);
            }
        }
    }

    fn search(&mut self, query: &str, mode: ZimSearchMode, limit: usize) -> Vec<ZimSearchHit> {
        let mut out = Vec::with_capacity(limit.clamp(1, 25));
        self.search_into(query, mode, limit, &mut out);
        out
    }

    fn read_article(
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

static ZIM_CATALOG: SpinMutex<Option<Arc<[ZimArchiveInfo]>>> = SpinMutex::new(None);
static ZIM_SCANNED: AtomicBool = AtomicBool::new(false);
static ZIM_ARCHIVE_COUNT: AtomicUsize = AtomicUsize::new(0);
// Up to 3 kept open (cached extent + Xapian + clusters).
static ZIM_ACTIVE: SpinMutex<Vec<OpenZim>> = SpinMutex::new(Vec::new());

fn scan_ext4_dir_for_zim(
    vol_idx: usize,
    rel_dir: &str,
    dir_buf: &mut String,
    path_buf: &mut String,
    out: &mut Vec<ZimArchiveInfo>,
) {
    write_zim_ext4_dir_into(dir_buf, vol_idx, rel_dir);
    let Ok(entries) = ext4::list_dir(dir_buf) else {
        return;
    };
    for e in entries {
        if e.is_dir || !is_zim_filename(&e.name) {
            continue;
        }
        write_zim_ext4_file_into(path_buf, vol_idx, rel_dir, &e.name);
        if out.iter().any(|z| z.path == *path_buf) {
            continue;
        }
        if let Ok(mut oz) = OpenZim::open(path_buf, &e.name) {
            out.push(oz.info());
        }
    }
}

fn scan_ntfs_dir_for_zim(dir: &str, path_buf: &mut String, out: &mut Vec<ZimArchiveInfo>) {
    let Ok(entries) = ntfs::list_dir(dir) else {
        return;
    };
    let trimmed_dir = dir.trim_end_matches('/');
    for e in entries {
        if e.is_dir || !is_zim_filename(&e.name) {
            continue;
        }
        write_zim_ntfs_file_into(path_buf, trimmed_dir, &e.name);
        if out.iter().any(|z| z.path == *path_buf) {
            continue;
        }
        if let Ok(mut oz) = OpenZim::open(path_buf, &e.name) {
            out.push(oz.info());
        }
    }
}

fn scan_catalog() -> Vec<ZimArchiveInfo> {
    let mut found = Vec::new();
    let mut dir_buf = String::with_capacity(64);
    let mut path_buf = String::with_capacity(128);
    let mut sub_buf = String::with_capacity(64);
    let n_ext4 = ext4::volume_count();
    for vi in 0..n_ext4 {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            scan_ext4_dir_for_zim(vi, base, &mut dir_buf, &mut path_buf, &mut found);
        }
        write_zim_ext4_dir_into(&mut dir_buf, vi, "/home");
        if let Ok(users) = ext4::list_dir(&dir_buf) {
            for u in users {
                if u.is_dir && !u.name.starts_with('.') {
                    for sub in ["/kiwix", "/zim", "/Downloads"] {
                        write_zim_home_sub_into(&mut sub_buf, &u.name, sub);
                        scan_ext4_dir_for_zim(
                            vi,
                            &sub_buf,
                            &mut dir_buf,
                            &mut path_buf,
                            &mut found,
                        );
                    }
                }
            }
        }
    }
    let n_ntfs = ntfs::volume_count();
    for ni in 0..n_ntfs {
        for sub in ["/kiwix", "/zim"] {
            write_zim_ntfs_dir_into(&mut dir_buf, ni, sub);
            scan_ntfs_dir_for_zim(&dir_buf, &mut path_buf, &mut found);
        }
    }
    for (full_path, name) in crate::exfat::discover_zims()
        .into_iter()
        .chain(crate::iso9660::discover_zims())
    {
        if !found.iter().any(|z| z.path == full_path)
            && let Ok(mut oz) = OpenZim::open(&full_path, &name)
        {
            let info = oz.info();
            let dup = found.iter().any(|z| {
                z.filename.eq_ignore_ascii_case(&info.filename) && z.size_bytes == info.size_bytes
            });
            if !dup {
                found.push(info);
            }
        }
    }
    found.sort_unstable_by_key(|z| core::cmp::Reverse(z.size_bytes));
    found
}

fn catalog_snapshot() -> Option<Arc<[ZimArchiveInfo]>> {
    ZIM_CATALOG.lock().as_ref().map(Arc::clone)
}

fn catalog_clone_vec() -> Vec<ZimArchiveInfo> {
    ZIM_CATALOG
        .lock()
        .as_deref()
        .map_or_else(Vec::new, <[ZimArchiveInfo]>::to_vec)
}

fn store_catalog(found: Vec<ZimArchiveInfo>, force: bool, t0: u64) {
    let ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
    if !found.is_empty() || force {
        let total_gib: u64 = found.iter().map(|z| z.size_bytes).sum::<u64>() / (1024 * 1024 * 1024);
        kprintln!(
            "[zim] Discovered {} Kiwix archive(s) ({} GiB total) in {}ms",
            found.len(),
            total_gib,
            ms
        );
    }
    let count = found.len();
    *ZIM_CATALOG.lock() = Some(Arc::from(found));
    ZIM_ARCHIVE_COUNT.store(count, Ordering::Release);
    ZIM_SCANNED.store(true, Ordering::Release);
    if force {
        ZIM_ACTIVE.lock().clear();
    }
}

fn ensure_catalog_ready() {
    if ZIM_SCANNED.load(Ordering::Acquire) {
        return;
    }
    let t0 = cpu::now_nanos();
    let found = scan_catalog();
    store_catalog(found, false, t0);
}

/// Discovers all `.zim` Kiwix archives across mounted `ext4` (NVMe + SATA AHCI) and `ntfs` volumes.
pub fn discover(force: bool) -> Vec<ZimArchiveInfo> {
    if ZIM_SCANNED.load(Ordering::Acquire) && !force {
        return catalog_clone_vec();
    }
    let t0 = cpu::now_nanos();
    let found = scan_catalog();
    store_catalog(found, force, t0);
    catalog_clone_vec()
}

static ZIM_SCANNING: AtomicBool = AtomicBool::new(false);
static ZIM_OFF_UI_SCANS: AtomicU64 = AtomicU64::new(0);

struct ZimScanGuard;

impl ZimScanGuard {
    fn enter() -> Self {
        ZIM_SCANNING.store(true, Ordering::Release);
        Self
    }
}

impl Drop for ZimScanGuard {
    fn drop(&mut self) {
        ZIM_SCANNING.store(false, Ordering::Release);
    }
}

/// Returns `true` once Kiwix ZIM archive discovery has populated the catalog.
pub fn is_scanned() -> bool {
    ZIM_SCANNED.load(Ordering::Acquire)
}

/// Returns `true` while an off-UI-thread Kiwix ZIM discovery scan is running.
pub fn is_scanning() -> bool {
    ZIM_SCANNING.load(Ordering::Acquire)
}

/// Returns the total number of completed off-UI-thread Kiwix ZIM discovery scans.
pub fn off_ui_scan_count() -> u64 {
    ZIM_OFF_UI_SCANS.load(Ordering::Acquire)
}

async fn ensure_catalog_later() {
    if ZIM_SCANNED.load(Ordering::Acquire) {
        return;
    }
    let _guard = ZimScanGuard::enter();
    let t0 = cpu::now_nanos();
    let found = crate::read_later::read_later(scan_catalog).await;
    store_catalog(found, false, t0);
    ZIM_OFF_UI_SCANS.fetch_add(1, Ordering::AcqRel);
}

/// Cooperative variant of [`discover`] that keeps the desktop responsive on slow NVMe disks.
pub async fn discover_later(force: bool) -> Vec<ZimArchiveInfo> {
    if !force {
        ensure_catalog_later().await;
        return catalog_clone_vec();
    }
    let _guard = ZimScanGuard::enter();
    let t0 = cpu::now_nanos();
    let found = crate::read_later::read_later(scan_catalog).await;
    store_catalog(found, true, t0);
    ZIM_OFF_UI_SCANS.fetch_add(1, Ordering::AcqRel);
    catalog_clone_vec()
}

pub fn archive_count() -> usize {
    ZIM_ARCHIVE_COUNT.load(Ordering::Acquire)
}

#[inline]
fn catalog_entry_view(z: &ZimArchiveInfo) -> ZimCatalogEntry<'_> {
    ZimCatalogEntry {
        path: &z.path,
        filename: &z.filename,
        title: &z.title,
        date: &z.date,
        size_bytes: z.size_bytes,
        has_title_xapian: z.has_title_xapian,
    }
}

fn resolve_in_catalog_ref<'a>(
    cat: &'a [ZimArchiveInfo],
    selector: &str,
) -> Result<&'a ZimArchiveInfo, String> {
    if cat.is_empty() {
        return Err(String::from("no .zim Kiwix archives discovered"));
    }
    let sel = selector.trim();
    resolve_zim_archive_index_by(cat, sel, catalog_entry_view)
        .map(|idx| &cat[idx])
        .ok_or_else(|| {
            let mut msg = String::new();
            write_zim_no_match_into(&mut msg, sel);
            msg
        })
}

fn with_open_zim<T>(
    info: &ZimArchiveInfo,
    f: impl FnOnce(&mut OpenZim) -> Result<T, String>,
) -> Result<T, String> {
    // Never mutate the shared ZIM cache during speculative `read_later` passes.
    if crate::read_later::is_reading() {
        let mut oz = OpenZim::open(&info.path, &info.filename)?;
        return f(&mut oz);
    }
    let cached = {
        let mut pool = ZIM_ACTIVE.lock();
        pool.iter()
            .position(|z| z.path == info.path)
            .map(|pos| pool.remove(pos))
    };
    let mut oz = match cached {
        Some(oz) => oz,
        None => OpenZim::open(&info.path, &info.filename)?,
    };
    let res = f(&mut oz);
    {
        let mut pool = ZIM_ACTIVE.lock();
        if let Some(pos) = pool.iter().position(|z| z.path == oz.path) {
            pool.remove(pos);
        }
        if pool.len() >= 3 {
            pool.remove(0);
        }
        pool.push(oz);
    }
    res
}

fn search_in_catalog(
    cat: &[ZimArchiveInfo],
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
    t0: u64,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let q = query.trim();
    if q.is_empty() {
        return Err(String::from("empty ZIM search query"));
    }
    let m = ZimSearchMode::parse(mode);
    let lim = limit.clamp(1, 25);

    let sel = archive.unwrap_or("").trim();
    if sel.eq_ignore_ascii_case("all") {
        if cat.is_empty() {
            return Err(String::from("no .zim Kiwix archives discovered"));
        }
        let mut top = [0usize; 5];
        let picked_len = select_top_zim_archives_by(cat, &mut top, catalog_entry_view);
        let per = (lim / picked_len.max(1)).max(2);
        let mut all_hits = Vec::with_capacity(picked_len.saturating_mul(per));
        for &idx in &top[..picked_len] {
            let z = &cat[idx];
            let _ = with_open_zim(z, |oz| {
                oz.search_into(q, m, per, &mut all_hits);
                Ok(())
            });
        }
        all_hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        all_hits.truncate(lim);
        let us = cpu::now_nanos().saturating_sub(t0) / 1000;
        return Ok((all_hits, String::from("all"), us));
    }

    let target = resolve_in_catalog_ref(cat, sel)?;
    let hits = with_open_zim(target, |oz| Ok(oz.search(q, m, lim)))?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    Ok((hits, target.filename.clone(), us))
}

pub fn search(
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let t0 = cpu::now_nanos();
    ensure_catalog_ready();
    let cat = catalog_snapshot();
    search_in_catalog(
        cat.as_deref().unwrap_or(&[]),
        query,
        archive,
        mode,
        limit,
        t0,
    )
}

/// Cooperative zero-clone variant of [`search`] borrowing caller query and selector slices.
pub async fn search_later_borrowed(
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    ensure_catalog_later().await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        let cat = catalog_snapshot();
        search_in_catalog(
            cat.as_deref().unwrap_or(&[]),
            query,
            archive,
            mode,
            limit,
            t0,
        )
    })
    .await
}

/// Cooperative variant of [`search`] that keeps the desktop responsive while reading ZIM indices.
pub async fn search_later(
    query: String,
    archive: Option<String>,
    mode: Option<String>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    search_later_borrowed(&query, archive.as_deref(), mode.as_deref(), limit).await
}

fn read_article_in_catalog(
    cat: &[ZimArchiveInfo],
    archive: &str,
    path: &str,
    max_chars: usize,
    offset: usize,
    raw: bool,
    t0: u64,
) -> Result<(ZimArticle, u64), String> {
    let target = resolve_in_catalog_ref(cat, archive)?;
    let art = with_open_zim(target, |oz| oz.read_article(path, max_chars, offset, raw))?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    Ok((art, us))
}

pub fn read_article(
    archive: &str,
    path: &str,
    max_chars: usize,
    offset: usize,
    raw: bool,
) -> Result<(ZimArticle, u64), String> {
    let t0 = cpu::now_nanos();
    ensure_catalog_ready();
    let cat = catalog_snapshot();
    read_article_in_catalog(
        cat.as_deref().unwrap_or(&[]),
        archive,
        path,
        max_chars,
        offset,
        raw,
        t0,
    )
}

/// Cooperative variant of [`read_article`] that keeps the desktop responsive while reading ZIM clusters.
pub async fn read_article_later(
    archive: String,
    path: String,
    max_chars: usize,
    offset: usize,
    raw: bool,
) -> Result<(ZimArticle, u64), String> {
    ensure_catalog_later().await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        let cat = catalog_snapshot();
        read_article_in_catalog(
            cat.as_deref().unwrap_or(&[]),
            &archive,
            &path,
            max_chars,
            offset,
            raw,
            t0,
        )
    })
    .await
}

fn catalog_json_view(z: &ZimArchiveInfo) -> ZimCatalogJsonView<'_> {
    ZimCatalogJsonView {
        filename: &z.filename,
        path: &z.path,
        size_bytes: z.size_bytes,
        major: z.major,
        minor: z.minor,
        article_count: z.article_count,
        cluster_count: z.cluster_count,
        title: &z.title,
        date: &z.date,
        language: &z.language,
        description: &z.description,
        has_title_xapian: z.has_title_xapian,
        has_fulltext_xapian: z.has_fulltext_xapian,
        has_title_listing_v1: z.has_title_listing_v1,
    }
}

pub fn format_catalog_json(list: &[ZimArchiveInfo]) -> String {
    let mut out = String::with_capacity(zim_catalog_json_capacity(list.len()));
    write_zim_catalog_json_into(&mut out, list.iter().map(catalog_json_view));
    out
}

pub fn format_catalog_text(list: &[ZimArchiveInfo]) -> String {
    let mut out = String::with_capacity(zim_catalog_text_capacity(list.len()));
    write_zim_catalog_text_into(&mut out, list.iter().map(catalog_json_view));
    out
}

pub fn format_hits_json(
    query: &str,
    archive: &str,
    mode: &str,
    us: u64,
    hits: &[ZimSearchHit],
) -> String {
    let mut out = String::with_capacity(zim_hits_json_capacity(
        query.len(),
        archive.len(),
        hits.len(),
    ));
    write_zim_hits_json_into(
        &mut out,
        query,
        archive,
        mode,
        us,
        hits.iter().map(|h| ZimHitJsonView {
            archive: &h.archive,
            path: &h.path,
            title: &h.title,
            score: h.score,
            source: h.source,
        }),
    );
    out
}

pub fn format_hits_text(query: &str, archive: &str, us: u64, hits: &[ZimSearchHit]) -> String {
    let mut out = String::with_capacity(zim_hits_text_capacity(
        query.len(),
        archive.len(),
        hits.len(),
    ));
    write_zim_hits_text_into(
        &mut out,
        query,
        archive,
        us,
        hits.iter().map(|h| ZimHitJsonView {
            archive: &h.archive,
            path: &h.path,
            title: &h.title,
            score: h.score,
            source: h.source,
        }),
    );
    out
}

pub fn format_article_json(art: &ZimArticle, us: u64) -> String {
    let mut out = String::with_capacity(zim_article_json_capacity(
        art.archive.len(),
        art.path.len(),
        art.title.len(),
        art.mime.len(),
        art.content.len(),
    ));
    write_zim_article_json_into(
        &mut out,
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
    out
}

pub const BROWSE_HTML: &str = r#"<!doctype html><html><head><meta charset="utf-8"><title>CranOS Offline Kiwix</title>
<style>body{background:#0b1020;color:#e2e8f0;font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px}
input,select,button{background:#151d33;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:8px 10px;font-size:14px}
button{background:#0284c7;border-color:#0284c7;cursor:pointer}.row{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.hit{padding:8px 10px;border-bottom:1px solid #1e293b;cursor:pointer}.hit:hover{background:#151d33}
pre{white-space:pre-wrap;background:#0f172a;border:1px solid #1e293b;padding:14px;border-radius:8px;max-height:70vh;overflow:auto}
.meta{color:#94a3b8;font-size:12px}</style></head><body>
<h2>CranOS Offline Kiwix Library</h2>
<div class="row"><select id="arch"></select><select id="mode"><option value="auto">Title + Xapian</option><option value="fulltext">Fulltext Xapian</option><option value="prefix">Prefix Binary Search</option></select>
<input id="q" style="flex:1;min-width:220px" placeholder="Search offline Wikipedia, StackOverflow, ArchWiki..." onkeydown="if(event.key==='Enter')go()">
<button onclick="go()">Search</button></div>
<div id="stat" class="meta">Loading catalog...</div><div id="hits"></div><pre id="art" style="display:none"></pre>
<script>
fetch('/zim/list').then(r=>r.json()).then(d=>{
  const s=document.getElementById('arch');
  s.innerHTML='<option value="all">Top 5 (newest)</option>'+d.archives.map(a=>`<option value="${a.filename}">${a.filename} (${(a.size_bytes/1e9).toFixed(2)} GB)</option>`).join('');
  document.getElementById('stat').textContent=`${d.count} archive(s) discovered on bare-metal storage`;
});
function go(){
  const a=encodeURIComponent(arch.value),q=encodeURIComponent(document.getElementById('q').value),m=mode.value;
  stat.textContent='Searching...';art.style.display='none';
  fetch(`/zim/search?archive=${a}&q=${q}&mode=${m}&limit=15`).then(r=>r.json()).then(d=>{
    if(!d.ok){stat.textContent='Error: '+d.error;return;}
    stat.textContent=`${d.count} hit(s) in ${(d.query_us/1000).toFixed(2)} ms (${d.archive})`;
    hits.innerHTML=d.hits.map(h=>`<div class="hit" onclick="openArt('${encodeURIComponent(h.archive)}','${encodeURIComponent(h.path)}')"><b>${h.title}</b> <span class="meta">[${h.archive} | ${h.path} | ${h.source}]</span></div>`).join('');
  });
}
function openArt(a,p){
  stat.textContent='Loading article...';
  fetch(`/zim/read?archive=${a}&path=${p}&max=24000`).then(r=>r.json()).then(d=>{
    if(!d.ok){stat.textContent='Error: '+d.error;return;}
    stat.innerHTML=`<b>${d.title}</b> (${d.total_chars} chars, ${(d.read_us/1000).toFixed(2)} ms) — <a style="color:#38bdf8" target="_blank" href="/zim/read?archive=${a}&path=${p}&raw=1">Raw HTML</a>`;
    art.textContent=d.content;art.style.display='block';
  });
}
</script></body></html>"#;
