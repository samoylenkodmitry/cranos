use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_fs::zim::ZimArchiveInfo;
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    write_zim_ext4_dir_into, write_zim_ext4_file_into, write_zim_home_sub_into,
    write_zim_ntfs_dir_into, write_zim_ntfs_file_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_zim_no_match_into;
use cranos_runtime::kernel_zim_config_hotpath::{
    ZimCatalogEntry, is_zim_filename, resolve_zim_archive_index_by,
};

use super::archive::{OpenZim, clear_active_pool};
use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::ntfs;
use crate::sync::SpinMutex;

static ZIM_CATALOG: SpinMutex<Option<Arc<[ZimArchiveInfo]>>> = SpinMutex::new(None);
static ZIM_SCANNED: AtomicBool = AtomicBool::new(false);
static ZIM_ARCHIVE_COUNT: AtomicUsize = AtomicUsize::new(0);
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

pub(super) fn catalog_snapshot() -> Option<Arc<[ZimArchiveInfo]>> {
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
        clear_active_pool();
    }
}

pub(super) fn ensure_catalog_ready() {
    if ZIM_SCANNED.load(Ordering::Acquire) {
        return;
    }
    let t0 = cpu::now_nanos();
    let found = scan_catalog();
    store_catalog(found, false, t0);
}

pub(super) async fn ensure_catalog_later() {
    if ZIM_SCANNED.load(Ordering::Acquire) {
        return;
    }
    let _guard = ZimScanGuard::enter();
    let t0 = cpu::now_nanos();
    let found = crate::read_later::read_later(scan_catalog).await;
    store_catalog(found, false, t0);
    ZIM_OFF_UI_SCANS.fetch_add(1, Ordering::AcqRel);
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
pub(super) fn catalog_entry_view(z: &ZimArchiveInfo) -> ZimCatalogEntry<'_> {
    ZimCatalogEntry {
        path: &z.path,
        filename: &z.filename,
        title: &z.title,
        date: &z.date,
        size_bytes: z.size_bytes,
        has_title_xapian: z.has_title_xapian,
    }
}

pub(super) fn resolve_in_catalog_ref<'a>(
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
