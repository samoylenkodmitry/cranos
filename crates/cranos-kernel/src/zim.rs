//! Pure-Rust bare-metal Kiwix OpenZIM (v5 / v6.0 / v6.1) offline archive reader.
//!
//! Auto-discovers `.zim` archives across mounted `ext4` (NVMe + SATA AHCI) and `ntfs`
//! partitions, handles >100 GiB 64-bit files with cached extent trees, decompresses
//! Zstd (`comp=5`) and XZ/LZMA2 (`comp=4`) clusters in pure Rust with a bounded LRU
//! cache, streams uncompressed blobs directly off disk (for multi-GB Xapian indices),
//! and combines embedded Xapian Glass B-tree search with O(log N) title binary search.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::zim_core::{
    self, DirEntryKind, HtmlMarkdownScratch, MAX_DIR_ENTRY_READ, ZimHeader, ZimHeaderError, le32,
    le64,
};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::ntfs;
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
    text_scratch: String,
    slug_scratch: String,
    md_scratch: HtmlMarkdownScratch,
}

fn parse_header(b: &[u8; 80]) -> Result<ZimHeader, String> {
    zim_core::parse_header(b).map_err(|e| match e {
        ZimHeaderError::BadMagic => String::from("bad ZIM magic"),
        ZimHeaderError::UnsupportedVersion { major, minor } => {
            format!("unsupported ZIM version {}.{}", major, minor)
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
    dec.reset(&mut cursor)
        .map_err(|e| format!("zstd reset: {:?}", e))?;
    let mut tmp = [0u8; 16384];
    while !dec.is_finished() || dec.can_collect() > 0 {
        if dec.can_collect() == 0 && !dec.is_finished() {
            dec.decode_blocks(
                &mut cursor,
                ruzstd::decoding::BlockDecodingStrategy::UptoBytes(65536),
            )
            .map_err(|e| format!("zstd decode: {:?}", e))?;
        }
        let avail = dec.can_collect();
        if avail == 0 {
            if dec.is_finished() {
                break;
            }
            continue;
        }
        let want = avail.min(tmp.len());
        let got = ruzstd::io_nostd::Read::read(&mut dec, &mut tmp[..want])
            .map_err(|e| format!("zstd read: {:?}", e))?;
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
        let got = lzma_rust2::Read::read(&mut reader, &mut tmp)
            .map_err(|e| format!("xz decode: {:?}", e))?;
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
        let mut mime_buf = vec![0u8; mime_cap];
        if mime_cap > 0 {
            file.read_exact_at(hdr.mime_list_pos, &mut mime_buf)?;
        }
        let mut mimes = Vec::new();
        let mut p = 0usize;
        while p < mime_buf.len() {
            let rel = mime_buf[p..]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(mime_buf.len() - p);
            if rel == 0 {
                break;
            }
            mimes.push(String::from(
                core::str::from_utf8(&mime_buf[p..p + rel]).unwrap_or("application/octet-stream"),
            ));
            p += rel + 1;
            if mimes.len() >= 1024 {
                break;
            }
        }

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
            text_scratch: String::new(),
            slug_scratch: String::new(),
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
        let mut lo = 0u32;
        let mut hi = self.hdr.article_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let len = self.read_entry_raw(mid, raw).ok()?;
            let e = zim_core::parse_dir_entry(&raw[..len]).ok()?;
            match zim_core::cmp_lossy_ns_bytes(e.ns, e.url, ns_want, url_want) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
                core::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    fn load_cluster_into_cache(
        &mut self,
        cluster_idx: u32,
        extended: bool,
        span: u64,
        co: u64,
    ) -> Result<usize, String> {
        let comp_len = (span - 1) as usize;
        if comp_len > MAX_COMPRESSED_CLUSTER {
            return Err(format!("compressed cluster too large ({} B)", comp_len));
        }
        let mut info = [0u8; 1];
        self.file.read_exact_at(co, &mut info)?;
        let comp = info[0] & 0x0F;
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
            other => return Err(format!("unsupported ZIM cluster compression {}", other)),
        }
        self.cluster_cache.push(CachedCluster {
            cluster_idx,
            extended,
            data: decomp,
        });
        Ok(self.cluster_cache.len() - 1)
    }

    fn read_blob_into(
        &mut self,
        cluster_idx: u32,
        blob_idx: u32,
        max_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        out.clear();
        if let Some(pos) = self
            .cluster_cache
            .iter()
            .position(|c| c.cluster_idx == cluster_idx)
        {
            if pos + 1 < self.cluster_cache.len() {
                let entry = self.cluster_cache.remove(pos);
                self.cluster_cache.push(entry);
            }
            let c = &self.cluster_cache[self.cluster_cache.len() - 1];
            let sl = slice_cluster_blob(&c.data, c.extended, blob_idx)?;
            let take = sl.len().min(max_bytes);
            out.extend_from_slice(&sl[..take]);
            return Ok(());
        }

        let (co, span) = self.cluster_file_span(cluster_idx)?;
        if span == 0 {
            return Err(String::from("empty ZIM cluster"));
        }
        let mut info = [0u8; 1];
        self.file.read_exact_at(co, &mut info)?;
        let comp = info[0] & 0x0F;
        let extended = (info[0] & 0x10) != 0;

        if comp == 0 || comp == 1 {
            let (boff, blen) = self
                .uncompressed_blob_location(cluster_idx, blob_idx)
                .ok_or_else(|| String::from("bad uncompressed blob offsets"))?;
            let take = (blen as usize).min(max_bytes);
            out.resize(take, 0);
            self.file.read_exact_at(boff, out)?;
            return Ok(());
        }

        let idx = self.load_cluster_into_cache(cluster_idx, extended, span, co)?;
        let c = &self.cluster_cache[idx];
        let sl = slice_cluster_blob(&c.data, c.extended, blob_idx)?;
        let take = sl.len().min(max_bytes);
        out.extend_from_slice(&sl[..take]);
        Ok(())
    }

    fn read_blob(
        &mut self,
        cluster_idx: u32,
        blob_idx: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.read_blob_into(cluster_idx, blob_idx, max_bytes, &mut out)?;
        Ok(out)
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
        let mut buf = core::mem::take(&mut self.blob_scratch);
        let ok = self.read_blob_into(cluster, blob, 512, &mut buf).is_ok();
        let out = if ok {
            let s = String::from_utf8_lossy(&buf);
            let trimmed = s.trim();
            if trimmed.is_empty() {
                String::new()
            } else {
                String::from(trimmed)
            }
        } else {
            String::new()
        };
        self.blob_scratch = buf;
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
            // Parse once first just to check redirect target index so `raw` can be overwritten on next hop.
            let target_opt = match zim_core::parse_dir_entry(&raw[..len])
                .map_err(String::from)?
                .kind
            {
                DirEntryKind::Redirect { target_idx } => Some(target_idx),
                DirEntryKind::Content { .. } => None,
            };
            if let Some(target_idx) = target_opt {
                idx = target_idx;
            } else {
                return zim_core::parse_dir_entry(&raw[..len]).map_err(String::from);
            }
        }
        Err(String::from("ZIM redirect loop"))
    }

    fn search_title_prefix(&mut self, query: &str, limit: usize) -> Vec<ZimSearchHit> {
        let q = query.trim();
        if q.is_empty() {
            return Vec::new();
        }
        let q_lower = q.to_ascii_lowercase();
        let mut variants: [String; 3] = [String::from(q), String::new(), String::new()];
        let mut v_count = 1usize;
        let mut chars = q.chars();
        if let Some(first) = chars.next() {
            let rest = chars.as_str();
            let mut tc = String::with_capacity(q.len());
            for uc in first.to_uppercase() {
                tc.push(uc);
            }
            tc.push_str(rest);
            if tc != variants[0] {
                variants[v_count] = tc;
                v_count += 1;
            }
        }
        if variants[..v_count].iter().all(|v| v != &q_lower) {
            variants[v_count] = q_lower.clone();
            v_count += 1;
        }

        let has_v1 = self.title_listing_blob.is_some();
        let total = self.title_entry_count();
        let cns = self.content_ns;
        let mut hits: Vec<ZimSearchHit> = Vec::with_capacity(limit);
        let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
        let mut slug_buf = core::mem::take(&mut self.slug_scratch);

        // Direct slug check on urlPtrPos (handles "Rust (programming language)" -> "Rust_(programming_language)").
        for v in &variants[..v_count] {
            let slug: &str = if v.as_bytes().contains(&b' ') {
                zim_core::replace_spaces_into(v, &mut slug_buf);
                &slug_buf
            } else {
                v.as_str()
            };
            if let Some(uidx) = self.find_url_exact_with_buf(cns, slug, &mut raw_buf)
                && let Ok(len) = self.read_entry_raw(uidx, &mut raw_buf)
                && let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len])
                && !hits
                    .iter()
                    .any(|h| zim_core::path_matches_ns_url(&h.path, e.ns, e.url))
            {
                let mut fp = String::new();
                zim_core::format_ns_path_into(&mut fp, e.ns, e.url);
                let mut title = String::new();
                zim_core::push_utf8_lossy(&mut title, e.display_title());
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
        let search_count = if has_v1 { 1 } else { v_count };
        for v in &variants[..search_count] {
            if hits.len() >= limit {
                break;
            }
            let target = if has_v1 { q_lower.as_str() } else { v.as_str() };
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
                if hits.len() >= limit {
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
                if hits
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
                let mut fp = String::new();
                zim_core::format_ns_path_into(&mut fp, e.ns, e.url);
                let mut title = String::new();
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
        hits.truncate(limit);
        hits
    }

    fn search_xapian(&mut self, query: &str, fulltext: bool, limit: usize) -> Vec<ZimSearchHit> {
        let loc = if fulltext {
            self.fulltext_xapian_loc
        } else {
            self.title_xapian_loc
        };
        let Some((boff, blen)) = loc else {
            return Vec::new();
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
                    return Vec::new();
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
        let mut out = Vec::with_capacity(raw_hits.len());
        let mut raw_buf = [0u8; MAX_DIR_ENTRY_READ];
        for (path, score) in raw_hits {
            let (ns, url) = zim_core::split_ns_path(&path, self.content_ns);
            let mut title = String::new();
            if let Some(u) = self.find_url_exact_with_buf(ns, url, &mut raw_buf)
                && let Ok(len) = self.read_entry_raw(u, &mut raw_buf)
                && let Ok(e) = zim_core::parse_dir_entry(&raw_buf[..len])
            {
                zim_core::push_utf8_lossy(&mut title, e.display_title());
            } else {
                title.push_str(url);
            }
            let mut norm_path = String::with_capacity(2 + url.len());
            norm_path.push(ns);
            norm_path.push('/');
            norm_path.push_str(url);
            out.push(ZimSearchHit {
                archive: self.filename.clone(),
                path: norm_path,
                title,
                score,
                source: src_tag,
            });
        }
        out
    }

    fn search(&mut self, query: &str, mode: &str, limit: usize) -> Vec<ZimSearchHit> {
        let lim = limit.clamp(1, 25);
        match mode {
            "prefix" => self.search_title_prefix(query, lim),
            "fulltext" => {
                let mut h = self.search_xapian(query, true, lim);
                if h.is_empty() {
                    h = self.search_xapian(query, false, lim);
                }
                if h.is_empty() {
                    h = self.search_title_prefix(query, lim);
                }
                h
            }
            _ => {
                // "auto" / "title": combine exact/prefix title lookup with Xapian title B-tree.
                let mut out = self.search_title_prefix(query, lim.min(4));
                let x_hits = self.search_xapian(query, false, lim);
                for xh in x_hits {
                    if !out.iter().any(|o| o.path == xh.path) {
                        out.push(xh);
                    }
                    if out.len() >= lim {
                        break;
                    }
                }
                if out.len() < lim && self.title_xapian_loc.is_none() {
                    for ph in self.search_title_prefix(query, lim) {
                        if !out.iter().any(|o| o.path == ph.path) {
                            out.push(ph);
                        }
                        if out.len() >= lim {
                            break;
                        }
                    }
                }
                out.truncate(lim);
                out
            }
        }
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
            .ok_or_else(|| format!("article '{}' not found in {}", raw_path, self.filename))?;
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
            let mut fp = String::new();
            zim_core::format_ns_path_into(&mut fp, entry.ns, entry.url);
            let mut title = String::new();
            zim_core::push_utf8_lossy(&mut title, entry.display_title());
            (fp, title, mime, cluster, blob)
        };
        let mime_str = self
            .mimes
            .get(mime as usize)
            .cloned()
            .unwrap_or_else(|| String::from("application/octet-stream"));
        let cap = if raw { 2 * 1024 * 1024 } else { 1024 * 1024 };
        if raw {
            let bytes = self.read_blob(cluster, blob, cap)?;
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

        let mut blob_buf = core::mem::take(&mut self.blob_scratch);
        let read_res = self.read_blob_into(cluster, blob, cap, &mut blob_buf);
        if let Err(e) = read_res {
            self.blob_scratch = blob_buf;
            return Err(e);
        }

        let mut text_buf = core::mem::take(&mut self.text_scratch);
        text_buf.clear();
        let limit = max_chars.clamp(200, 64_000);
        let (total_chars, page) = if mime_str.contains("html") {
            let html = String::from_utf8_lossy(&blob_buf);
            let mut md_scratch = core::mem::take(&mut self.md_scratch);
            zim_core::html_to_markdown_into(&html, 256 * 1024, &mut md_scratch, &mut text_buf);
            self.md_scratch = md_scratch;
            zim_core::slice_chars_window(&text_buf, offset, limit)
        } else {
            zim_core::push_utf8_lossy(&mut text_buf, &blob_buf);
            zim_core::slice_chars_window(&text_buf, offset, limit)
        };
        self.blob_scratch = blob_buf;
        self.text_scratch = text_buf;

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

static mut ZIM_CATALOG: Vec<ZimArchiveInfo> = Vec::new();
static mut ZIM_SCANNED: bool = false;
static mut ZIM_ACTIVE: Vec<OpenZim> = Vec::new(); // up to 3 kept open (cached extent + Xapian + clusters)

fn scan_ext4_dir_for_zim(vol_idx: usize, rel_dir: &str, out: &mut Vec<ZimArchiveInfo>) {
    let full_dir = format!("vol{}:{}", vol_idx, rel_dir);
    let Ok(entries) = ext4::list_dir(&full_dir) else {
        return;
    };
    for e in entries {
        if e.is_dir {
            continue;
        }
        let nb = e.name.as_bytes();
        if nb.len() <= 4 || !nb[nb.len() - 4..].eq_ignore_ascii_case(b".zim") {
            continue;
        }
        let full_path = if rel_dir == "/" {
            format!("vol{}:/{}", vol_idx, e.name)
        } else {
            format!("vol{}:{}/{}", vol_idx, rel_dir, e.name)
        };
        if out.iter().any(|z| z.path == full_path) {
            continue;
        }
        if let Ok(mut oz) = OpenZim::open(&full_path, &e.name) {
            out.push(oz.info());
        }
    }
}

fn scan_ntfs_dir_for_zim(dir: &str, out: &mut Vec<ZimArchiveInfo>) {
    let Ok(entries) = ntfs::list_dir(dir) else {
        return;
    };
    for e in entries {
        if e.is_dir {
            continue;
        }
        let nb = e.name.as_bytes();
        if nb.len() <= 4 || !nb[nb.len() - 4..].eq_ignore_ascii_case(b".zim") {
            continue;
        }
        let full_path = format!("{}/{}", dir.trim_end_matches('/'), e.name);
        if out.iter().any(|z| z.path == full_path) {
            continue;
        }
        if let Ok(mut oz) = OpenZim::open(&full_path, &e.name) {
            out.push(oz.info());
        }
    }
}

fn scan_catalog() -> Vec<ZimArchiveInfo> {
    let mut found = Vec::new();
    let n_ext4 = ext4::volume_count();
    for vi in 0..n_ext4 {
        for base in ["/kiwix", "/zim", "/cranos/kiwix", "/cranos/zim", "/"] {
            scan_ext4_dir_for_zim(vi, base, &mut found);
        }
        if let Ok(users) = ext4::list_dir(&format!("vol{}:/home", vi)) {
            for u in users {
                if u.is_dir && !u.name.starts_with('.') {
                    for sub in ["/kiwix", "/zim", "/Downloads"] {
                        let p = format!("/home/{}{}", u.name, sub);
                        scan_ext4_dir_for_zim(vi, &p, &mut found);
                    }
                }
            }
        }
    }
    let n_ntfs = ntfs::volume_count();
    for ni in 0..n_ntfs {
        for sub in ["/kiwix", "/zim"] {
            let p = format!("/ntfs{}{}", ni, sub);
            scan_ntfs_dir_for_zim(&p, &mut found);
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
    found.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    found
}

fn commit_catalog(found: Vec<ZimArchiveInfo>, force: bool, t0: u64) -> Vec<ZimArchiveInfo> {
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
    unsafe {
        *(&raw mut ZIM_CATALOG) = found.clone();
        *(&raw mut ZIM_SCANNED) = true;
        if force {
            (*(&raw mut ZIM_ACTIVE)).clear();
        }
    }
    found
}

/// Discovers all `.zim` Kiwix archives across mounted `ext4` (NVMe + SATA AHCI) and `ntfs` volumes.
pub fn discover(force: bool) -> Vec<ZimArchiveInfo> {
    unsafe {
        if *(&raw const ZIM_SCANNED) && !force {
            return (*(&raw const ZIM_CATALOG)).clone();
        }
    }
    let t0 = cpu::now_nanos();
    let found = scan_catalog();
    commit_catalog(found, force, t0)
}

/// Cooperative variant of [`discover`] that keeps the desktop responsive on slow NVMe disks.
pub async fn discover_later(force: bool) -> Vec<ZimArchiveInfo> {
    unsafe {
        if *(&raw const ZIM_SCANNED) && !force {
            return (*(&raw const ZIM_CATALOG)).clone();
        }
    }
    let t0 = cpu::now_nanos();
    let found = crate::read_later::read_later(scan_catalog).await;
    commit_catalog(found, force, t0)
}

pub fn archive_count() -> usize {
    unsafe { (*(&raw const ZIM_CATALOG)).len() }
}

fn resolve_in_catalog(cat: &[ZimArchiveInfo], selector: &str) -> Result<ZimArchiveInfo, String> {
    if cat.is_empty() {
        return Err(String::from("no .zim Kiwix archives discovered"));
    }
    let sel = selector.trim();
    if sel.is_empty() {
        return Ok(cat[0].clone());
    }
    if let Some(exact) = cat
        .iter()
        .find(|z| z.path.eq_ignore_ascii_case(sel) || z.filename.eq_ignore_ascii_case(sel))
    {
        return Ok(exact.clone());
    }
    let low = sel.to_ascii_lowercase();
    let mut matches: Vec<&ZimArchiveInfo> = cat
        .iter()
        .filter(|z| {
            zim_core::contains_ascii_ignore_case(&z.filename, &low)
                || zim_core::contains_ascii_ignore_case(&z.title, &low)
        })
        .collect();
    if matches.is_empty() {
        return Err(format!("no Kiwix archive matches '{}'", sel));
    }
    // Prefer full edition (`_all_`) and newest date, then Xapian-indexed and larger archives.
    matches.sort_by(|a, b| {
        let a_all = a.filename.contains("_all_");
        let b_all = b.filename.contains("_all_");
        let a_x = a.has_title_xapian;
        let b_x = b.has_title_xapian;
        b_all
            .cmp(&a_all)
            .then_with(|| b.date.cmp(&a.date))
            .then_with(|| b_x.cmp(&a_x))
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    Ok(matches[0].clone())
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
    unsafe {
        let pool = &mut *(&raw mut ZIM_ACTIVE);
        if let Some(pos) = pool.iter().position(|z| z.path == info.path) {
            if pos + 1 < pool.len() {
                let item = pool.remove(pos);
                pool.push(item);
            }
            let last = pool.len() - 1;
            return f(&mut pool[last]);
        }
        let oz = OpenZim::open(&info.path, &info.filename)?;
        if pool.len() >= 3 {
            pool.remove(0);
        }
        pool.push(oz);
        let last = pool.len() - 1;
        f(&mut pool[last])
    }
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
    let m = mode.unwrap_or("auto").trim().to_ascii_lowercase();
    let lim = limit.clamp(1, 25);

    let sel = archive.unwrap_or("").trim();
    if sel.eq_ignore_ascii_case("all") {
        if cat.is_empty() {
            return Err(String::from("no .zim Kiwix archives discovered"));
        }
        let mut order: Vec<usize> = (0..cat.len()).collect();
        order.sort_by(|&ai, &bi| {
            let a = &cat[ai];
            let b = &cat[bi];
            b.date
                .cmp(&a.date)
                .then_with(|| b.size_bytes.cmp(&a.size_bytes))
        });
        let mut picked: Vec<&ZimArchiveInfo> = Vec::with_capacity(5);
        let mut stems: Vec<String> = Vec::with_capacity(5);
        for idx in order {
            let z = &cat[idx];
            let stem = z
                .filename
                .rsplit_once('_')
                .map(|(a, _)| a)
                .unwrap_or(&z.filename);
            if !stems
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(stem))
            {
                stems.push(String::from(stem));
                picked.push(z);
                if picked.len() >= 5 {
                    break;
                }
            }
        }
        let per = (lim / picked.len().max(1)).max(2);
        let mut all_hits = Vec::with_capacity(lim);
        for z in picked {
            if let Ok(mut h) = with_open_zim(z, |oz| Ok(oz.search(q, &m, per))) {
                all_hits.append(&mut h);
            }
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

    let target = resolve_in_catalog(cat, sel)?;
    let hits = with_open_zim(&target, |oz| Ok(oz.search(q, &m, lim)))?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    Ok((hits, target.filename, us))
}

pub fn search(
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let t0 = cpu::now_nanos();
    let cat = discover(false);
    search_in_catalog(&cat, query, archive, mode, limit, t0)
}

/// Cooperative variant of [`search`] that keeps the desktop responsive while reading ZIM indices.
pub async fn search_later(
    query: String,
    archive: Option<String>,
    mode: Option<String>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let cat = discover_later(false).await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        search_in_catalog(&cat, &query, archive.as_deref(), mode.as_deref(), limit, t0)
    })
    .await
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
    let target = resolve_in_catalog(cat, archive)?;
    let art = with_open_zim(&target, |oz| oz.read_article(path, max_chars, offset, raw))?;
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
    let cat = discover(false);
    read_article_in_catalog(&cat, archive, path, max_chars, offset, raw, t0)
}

/// Cooperative variant of [`read_article`] that keeps the desktop responsive while reading ZIM clusters.
pub async fn read_article_later(
    archive: String,
    path: String,
    max_chars: usize,
    offset: usize,
    raw: bool,
) -> Result<(ZimArticle, u64), String> {
    let cat = discover_later(false).await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        read_article_in_catalog(&cat, &archive, &path, max_chars, offset, raw, t0)
    })
    .await
}

pub fn format_catalog_json(list: &[ZimArchiveInfo]) -> String {
    let mut out = String::with_capacity(32 + list.len() * 256);
    let _ = write!(out, "{{\"ok\":true,\"count\":{},\"archives\":[", list.len());
    for (i, z) in list.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"filename\":\"");
        zim_core::write_json_escaped(&mut out, &z.filename);
        out.push_str("\",\"path\":\"");
        zim_core::write_json_escaped(&mut out, &z.path);
        let _ = write!(
            out,
            "\",\"size_bytes\":{},\"version\":\"{}.{}\",\"articles\":{},\"clusters\":{},\"title\":\"",
            z.size_bytes, z.major, z.minor, z.article_count, z.cluster_count
        );
        zim_core::write_json_escaped(&mut out, &z.title);
        out.push_str("\",\"date\":\"");
        zim_core::write_json_escaped(&mut out, &z.date);
        out.push_str("\",\"lang\":\"");
        zim_core::write_json_escaped(&mut out, &z.language);
        out.push_str("\",\"description\":\"");
        zim_core::write_json_escaped(&mut out, &z.description);
        let _ = write!(
            out,
            "\",\"xapian_title\":{},\"xapian_full\":{},\"title_v1\":{}}}",
            z.has_title_xapian, z.has_fulltext_xapian, z.has_title_listing_v1
        );
    }
    out.push_str("]}\n");
    out
}

pub fn format_catalog_text(list: &[ZimArchiveInfo]) -> String {
    if list.is_empty() {
        return String::from("No offline Kiwix .zim archives found on mounted ext4/NTFS disks.");
    }
    let total_gib: u64 = list.iter().map(|z| z.size_bytes).sum::<u64>() / (1024 * 1024 * 1024);
    let mut out = String::with_capacity(64 + list.len().min(48) * 96);
    let _ = writeln!(
        out,
        "Offline Kiwix archives ({} files, {} GiB total):",
        list.len(),
        total_gib
    );
    for (i, z) in list.iter().take(48).enumerate() {
        let xtag = match (z.has_title_xapian, z.has_fulltext_xapian) {
            (true, true) => "xapian:title+full",
            (true, false) => "xapian:title",
            (false, true) => "xapian:full",
            (false, false) => "prefix-only",
        };
        let date = if z.date.is_empty() { "-" } else { &z.date };
        if z.size_bytes >= 1024 * 1024 * 1024 {
            let _ = writeln!(
                out,
                "{}. {} ({}.{} GiB, v{}.{}, {} entries, {}, {})",
                i + 1,
                z.filename,
                z.size_bytes / (1024 * 1024 * 1024),
                (z.size_bytes / (102 * 1024 * 1024)) % 10,
                z.major,
                z.minor,
                z.article_count,
                date,
                xtag
            );
        } else {
            let _ = writeln!(
                out,
                "{}. {} ({} MiB, v{}.{}, {} entries, {}, {})",
                i + 1,
                z.filename,
                z.size_bytes / (1024 * 1024),
                z.major,
                z.minor,
                z.article_count,
                date,
                xtag
            );
        }
    }
    out
}

pub fn format_hits_json(
    query: &str,
    archive: &str,
    mode: &str,
    us: u64,
    hits: &[ZimSearchHit],
) -> String {
    let mut out = String::with_capacity(96 + query.len() + archive.len() + hits.len() * 144);
    out.push_str("{\"ok\":true,\"query\":\"");
    zim_core::write_json_escaped(&mut out, query);
    out.push_str("\",\"archive\":\"");
    zim_core::write_json_escaped(&mut out, archive);
    out.push_str("\",\"mode\":\"");
    zim_core::write_json_escaped(&mut out, mode);
    let _ = write!(
        out,
        "\",\"query_us\":{},\"count\":{},\"hits\":[",
        us,
        hits.len()
    );
    for (i, h) in hits.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"archive\":\"");
        zim_core::write_json_escaped(&mut out, &h.archive);
        out.push_str("\",\"path\":\"");
        zim_core::write_json_escaped(&mut out, &h.path);
        out.push_str("\",\"title\":\"");
        zim_core::write_json_escaped(&mut out, &h.title);
        let _ = write!(
            out,
            "\",\"score\":{:.2},\"source\":\"{}\"}}",
            h.score, h.source
        );
    }
    out.push_str("]}\n");
    out
}

pub fn format_hits_text(query: &str, archive: &str, us: u64, hits: &[ZimSearchHit]) -> String {
    if hits.is_empty() {
        return format!("zim_search('{}' in {}, {}us): 0 hits", query, archive, us);
    }
    let mut out = String::with_capacity(64 + query.len() + archive.len() + hits.len() * 80);
    let _ = writeln!(
        out,
        "zim_search('{}' in {}, {} hits in {}us):",
        query,
        archive,
        hits.len(),
        us
    );
    for (i, h) in hits.iter().enumerate() {
        let _ = writeln!(
            out,
            "{}. [{}] {} -> {} ({})",
            i + 1,
            h.archive,
            h.title,
            h.path,
            h.source
        );
    }
    out
}

pub fn format_article_json(art: &ZimArticle, us: u64) -> String {
    let mut out = String::with_capacity(
        160 + art.archive.len()
            + art.path.len()
            + art.title.len()
            + art.mime.len()
            + art.content.len(),
    );
    out.push_str("{\"ok\":true,\"archive\":\"");
    zim_core::write_json_escaped(&mut out, &art.archive);
    out.push_str("\",\"path\":\"");
    zim_core::write_json_escaped(&mut out, &art.path);
    out.push_str("\",\"title\":\"");
    zim_core::write_json_escaped(&mut out, &art.title);
    out.push_str("\",\"mime\":\"");
    zim_core::write_json_escaped(&mut out, &art.mime);
    let _ = write!(
        out,
        "\",\"total_chars\":{},\"offset\":{},\"read_us\":{},\"content\":\"",
        art.total_chars, art.offset, us
    );
    zim_core::write_json_escaped(&mut out, &art.content);
    out.push_str("\"}\n");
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
