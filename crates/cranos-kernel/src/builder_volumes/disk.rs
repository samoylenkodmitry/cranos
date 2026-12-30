use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_MAX_BYTES, BUILDER_CACHE_MIN_BYTES, BuilderExtentMap,
};

use crate::ext4;
use crate::file_claim::FileClaim;
use crate::nvme;

static BUILDER_CACHE_IN_USE: AtomicBool = AtomicBool::new(false);

struct CacheUseGuard;

impl CacheUseGuard {
    fn try_acquire() -> Option<Self> {
        BUILDER_CACHE_IN_USE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self)
    }
}

impl Drop for CacheUseGuard {
    fn drop(&mut self) {
        BUILDER_CACHE_IN_USE.store(false, Ordering::Release);
    }
}

// Persistent writable NVMe extent-backed scratch/cache block device shared symmetrically by
// both AMD SVM (`BlkBacking::BuilderCache`) and Intel VT-x (`VtxBlkStorage`).
pub struct BuilderScratchDisk {
    map: BuilderExtentMap,
    disk: nvme::OpenDisk,
    failed: bool,
    _claim: Option<FileClaim>,
    _guard: CacheUseGuard,
}

impl BuilderScratchDisk {
    pub fn byte_len(&self) -> u64 {
        self.map.byte_len()
    }

    pub(super) fn extent_count(&self) -> usize {
        self.map.extent_count()
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    pub fn read(&mut self, offset: u64, mut dst: &mut [u8]) -> bool {
        let disk = &mut self.disk;
        self.map.visit_ranges(offset, dst.len(), |phys, len| {
            let (part, rest) = core::mem::take(&mut dst).split_at_mut(len);
            dst = rest;
            disk.read(phys, part).is_ok()
        })
    }

    pub fn write(&mut self, offset: u64, mut src: &[u8]) -> bool {
        if self.failed {
            return false;
        }
        let disk = &mut self.disk;
        let failed = &mut self.failed;
        let ok = self.map.visit_ranges(offset, src.len(), |phys, len| {
            let (part, rest) = src.split_at(len);
            src = rest;
            if disk.write(phys, part).is_err() {
                *failed = true;
                return false;
            }
            true
        });
        if !ok {
            self.failed = true;
        }
        ok && !self.failed
    }

    pub fn flush(&mut self) -> bool {
        if self.disk.flush().is_err() {
            self.failed = true;
        }
        !self.failed
    }
}

impl Drop for BuilderScratchDisk {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

#[cfg(feature = "wgpu-custom")]
pub(super) fn open_cache_sync_at(path: &str) -> Result<BuilderScratchDisk, String> {
    let guard = CacheUseGuard::try_acquire()
        .ok_or_else(|| String::from("builder cache disk already in use by another build"))?;
    let mut file = ext4::OpenFile::open(path).map_err(String::from)?;
    let raw_len = file.size();
    let aligned_len = raw_len & !4095u64;
    if !(BUILDER_CACHE_MIN_BYTES..=BUILDER_CACHE_MAX_BYTES).contains(&aligned_len) {
        return Err(String::from(
            "builder cache image size out of supported range",
        ));
    }
    let (disk_idx, part_start, _) = ext4::locate(path).map_err(String::from)?;
    if !ext4::is_settled(disk_idx, part_start).map_err(String::from)? {
        return Err(String::from(
            "builder cache host ext4 partition has unsettled journal",
        ));
    }
    let (ext_disk, sector_size, extents) = file
        .verified_nvme_extents(aligned_len)
        .map_err(String::from)?;
    let map =
        BuilderExtentMap::new(ext_disk, sector_size, aligned_len, extents).map_err(String::from)?;
    let disk = nvme::OpenDisk::new(map.disk_idx()).map_err(String::from)?;
    Ok(BuilderScratchDisk {
        map,
        disk,
        failed: false,
        _claim: None,
        _guard: guard,
    })
}

pub(super) async fn open_cache_async_at(path: &str) -> Result<BuilderScratchDisk, String> {
    let guard = CacheUseGuard::try_acquire()
        .ok_or_else(|| String::from("builder cache disk already in use by another build"))?;
    let file = ext4::OpenFile::open(path).map_err(String::from)?;
    let aligned_len = file.size() & !4095u64;
    if !(BUILDER_CACHE_MIN_BYTES..=BUILDER_CACHE_MAX_BYTES).contains(&aligned_len) {
        return Err(String::from(
            "builder cache image size out of supported range",
        ));
    }
    let (disk_idx, part_start, _) = ext4::locate(path).map_err(String::from)?;
    let has_service_map = crate::storage_bridge::LEASES
        .lock()
        .file_map(disk_idx, part_start)
        .is_some();
    let (claim_opt, ext_disk, sector_size, extents) = if has_service_map {
        let claim = FileClaim::take(path, aligned_len)
            .await
            .map_err(String::from)?;
        let sector_size = nvme::disk_info(claim.disk)
            .ok_or_else(|| String::from("missing NVMe namespace for builder cache"))?
            .sector_size;
        let ext_disk = claim.disk;
        let extents = claim.extents.clone();
        (Some(claim), ext_disk, sector_size, extents)
    } else {
        if !ext4::is_settled(disk_idx, part_start).map_err(String::from)? {
            return Err(String::from(
                "builder cache host ext4 partition has unsettled journal",
            ));
        }
        let mut f = file;
        let (ext_disk, sector_size, extents) =
            f.verified_nvme_extents(aligned_len).map_err(String::from)?;
        (None, ext_disk, sector_size, extents)
    };
    let map =
        BuilderExtentMap::new(ext_disk, sector_size, aligned_len, extents).map_err(String::from)?;
    let disk = nvme::OpenDisk::new(map.disk_idx()).map_err(String::from)?;
    Ok(BuilderScratchDisk {
        map,
        disk,
        failed: false,
        _claim: claim_opt,
        _guard: guard,
    })
}
