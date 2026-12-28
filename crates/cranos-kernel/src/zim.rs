//! Pure-Rust bare-metal Kiwix OpenZIM (v5 / v6.0 / v6.1) offline archive reader.
//!
//! Auto-discovers `.zim` archives across mounted `ext4`, `ntfs`, `exfat`, and `iso9660`
//! partitions via `cranos-fs`, combining embedded Xapian Glass B-tree search with O(log N)
//! title binary search.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_fs::zim::{ZimArchive, ZimReader};
pub use cranos_fs::zim::{ZimArchiveInfo, ZimArticle, ZimSearchHit};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    write_zim_ext4_dir_into, write_zim_ext4_file_into, write_zim_home_sub_into,
    write_zim_ntfs_dir_into, write_zim_ntfs_file_into, zim_article_json_capacity,
    zim_catalog_json_capacity, zim_catalog_text_capacity, zim_hits_json_capacity,
    zim_hits_text_capacity,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, ZimCatalogJsonView, ZimHitJsonView, write_zim_article_json_into,
    write_zim_catalog_json_into, write_zim_catalog_text_into, write_zim_hits_json_into,
    write_zim_hits_text_into, write_zim_no_match_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    ZimCatalogEntry, ZimSearchMode, is_zim_filename, resolve_zim_archive_index_by,
    select_top_zim_archives_by,
};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::ntfs;
use crate::sync::SpinMutex;
use crate::xapian::GlassIndex;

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
}

impl ZimReader for BackingFile {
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

struct OpenZim {
    inner: ZimArchive<BackingFile>,
    title_xapian: Option<GlassIndex>,
    fulltext_xapian: Option<GlassIndex>,
}

impl OpenZim {
    fn open(path: &str, filename: &str) -> Result<Self, String> {
        let file = BackingFile::open(path)?;
        let inner = ZimArchive::open(file, path, filename)?;
        Ok(Self {
            inner,
            title_xapian: None,
            fulltext_xapian: None,
        })
    }

    fn info(&mut self) -> ZimArchiveInfo {
        self.inner.info()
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
            self.inner.fulltext_xapian_loc
        } else {
            self.inner.title_xapian_loc
        };
        let Some((boff, blen)) = loc else {
            return;
        };
        let slot = if fulltext {
            &mut self.fulltext_xapian
        } else {
            &mut self.title_xapian
        };
        let raw_hits = {
            let file = &mut self.inner.file;
            let mut reader = |off: u64, dst: &mut [u8]| file.read_exact_at(off, dst);
            if slot.is_none() {
                match GlassIndex::open(boff, blen, &mut reader) {
                    Ok(idx) => *slot = Some(idx),
                    Err(e) => {
                        kprintln!(
                            "[zim] Xapian open failed for {}: {}",
                            self.inner.filename,
                            e
                        );
                        return;
                    }
                }
            }
            match slot.as_mut() {
                Some(idx) => idx.search(query, limit, &mut reader),
                None => Vec::new(),
            }
        };
        let src_tag = if fulltext {
            "xapian-full"
        } else {
            "xapian-title"
        };
        self.inner
            .append_indexed_hits_into(raw_hits, src_tag, limit, dedup_from, out);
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
            ZimSearchMode::Prefix => self.inner.search_title_prefix_into(query, lim, out),
            ZimSearchMode::Fulltext => {
                self.search_xapian_into(query, true, lim, None, out);
                if out.len() == start {
                    self.search_xapian_into(query, false, lim, None, out);
                }
                if out.len() == start {
                    self.inner.search_title_prefix_into(query, lim, out);
                }
            }
            ZimSearchMode::Auto => {
                if self.inner.title_xapian_loc.is_none() {
                    self.inner.search_title_prefix_into(query, lim, out);
                    return;
                }
                self.inner.search_title_prefix_into(query, lim.min(4), out);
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
        self.inner.read_article(raw_path, max_chars, offset, raw)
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
            .position(|z| z.inner.path == info.path)
            .map(|pos| pool.remove(pos))
    };
    let mut oz = match cached {
        Some(oz) => oz,
        None => OpenZim::open(&info.path, &info.filename)?,
    };
    let res = f(&mut oz);
    {
        let mut pool = ZIM_ACTIVE.lock();
        if let Some(pos) = pool.iter().position(|z| z.inner.path == oz.inner.path) {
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
