use alloc::string::String;
use alloc::vec::Vec;

use cranos_fs::zim::{ZimArchive, ZimArchiveInfo, ZimArticle, ZimReader, ZimSearchHit};
use cranos_runtime::kernel_zim_config_hotpath::ZimSearchMode;

use crate::ext4;
use crate::kprintln;
use crate::ntfs;
use crate::sync::SpinMutex;
use crate::xapian::GlassIndex;

// Up to 3 kept open (cached extent + Xapian + clusters).
static ZIM_ACTIVE: SpinMutex<Vec<OpenZim>> = SpinMutex::new(Vec::new());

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

pub(super) struct OpenZim {
    inner: ZimArchive<BackingFile>,
    title_xapian: Option<GlassIndex>,
    fulltext_xapian: Option<GlassIndex>,
}

impl OpenZim {
    pub(super) fn open(path: &str, filename: &str) -> Result<Self, String> {
        let file = BackingFile::open(path)?;
        let inner = ZimArchive::open(file, path, filename)?;
        Ok(Self {
            inner,
            title_xapian: None,
            fulltext_xapian: None,
        })
    }

    pub(super) fn info(&mut self) -> ZimArchiveInfo {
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

    pub(super) fn search_into(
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

    pub(super) fn search(
        &mut self,
        query: &str,
        mode: ZimSearchMode,
        limit: usize,
    ) -> Vec<ZimSearchHit> {
        let mut out = Vec::with_capacity(limit.clamp(1, 25));
        self.search_into(query, mode, limit, &mut out);
        out
    }

    pub(super) fn read_article(
        &mut self,
        raw_path: &str,
        max_chars: usize,
        offset: usize,
        raw: bool,
    ) -> Result<ZimArticle, String> {
        self.inner.read_article(raw_path, max_chars, offset, raw)
    }
}

pub(super) fn clear_active_pool() {
    ZIM_ACTIVE.lock().clear();
}

pub(super) fn with_open_zim<T>(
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
