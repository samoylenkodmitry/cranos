// Persistent writable builder scratch/cache disk & optional read-only offline toolchain volume.
//
// Auto-discovers optional volumes on NVMe data partitions (`vol0:`/`vol1:`) while preserving
// strict base-ISO independence: when absent, CranOS boots and executes disposable builds cleanly
// with zero errors.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_CANDIDATE_PATHS, BUILDER_CACHE_MAX_BYTES, BUILDER_CACHE_MIN_BYTES,
    BUILDER_TOOLCHAIN_CANDIDATE_PATHS, BUILDER_TOOLCHAIN_MAX_BYTES, BuilderExtentMap,
    BuilderVolumeStatusView, is_disabled_volume_arg,
};

use crate::ext4;
use crate::file_claim::FileClaim;
use crate::nvme;
use crate::svm_mmio::GuestDiskFile;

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
fn open_cache_sync_at(path: &str) -> Result<BuilderScratchDisk, String> {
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

async fn open_cache_async_at(path: &str) -> Result<BuilderScratchDisk, String> {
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

fn open_toolchain_at(path: &str) -> Result<GuestDiskFile, String> {
    let file = GuestDiskFile::open(path)?;
    if file.size() == 0 || file.size() > BUILDER_TOOLCHAIN_MAX_BYTES {
        return Err(String::from(
            "optional toolchain image size out of supported range",
        ));
    }
    Ok(file)
}

pub struct BuilderAttachments {
    pub cache: Option<BuilderScratchDisk>,
    pub toolchain: Option<GuestDiskFile>,
}

// Opens optional persistent scratch/cache and offline toolchain volumes asynchronously.
// Absence during auto-discovery (`None`) is non-fatal so the base ISO works independently.
pub async fn open_attachments_async(
    explicit_cache: Option<&str>,
    explicit_toolchain: Option<&str>,
) -> Result<BuilderAttachments, String> {
    let cache = if is_disabled_volume_arg(explicit_cache) {
        None
    } else if let Some(path) = explicit_cache.map(str::trim).filter(|s| !s.is_empty()) {
        Some(open_cache_async_at(path).await?)
    } else {
        let mut found = None;
        for candidate in BUILDER_CACHE_CANDIDATE_PATHS {
            if let Ok(disk) = open_cache_async_at(candidate).await {
                crate::kprintln!(
                    "[builder] attached persistent rw scratch cache {} ({} MiB, {} extents)",
                    candidate,
                    disk.byte_len() >> 20,
                    disk.map.extent_count()
                );
                found = Some(disk);
                break;
            }
        }
        found
    };

    let toolchain = if is_disabled_volume_arg(explicit_toolchain) {
        None
    } else if let Some(path) = explicit_toolchain.map(str::trim).filter(|s| !s.is_empty()) {
        Some(open_toolchain_at(path)?)
    } else {
        let mut found = None;
        for candidate in BUILDER_TOOLCHAIN_CANDIDATE_PATHS {
            if let Ok(file) = open_toolchain_at(candidate) {
                crate::kprintln!(
                    "[builder] attached optional ro toolchain {} ({} MiB)",
                    candidate,
                    file.size() >> 20
                );
                found = Some(file);
                break;
            }
        }
        found
    };

    Ok(BuilderAttachments { cache, toolchain })
}

// Synchronous variant used by `build_service::run_workspace_sync`.
#[cfg(feature = "wgpu-custom")]
pub fn open_attachments_sync(
    explicit_cache: Option<&str>,
    explicit_toolchain: Option<&str>,
) -> Result<BuilderAttachments, String> {
    let cache = if is_disabled_volume_arg(explicit_cache) {
        None
    } else if let Some(path) = explicit_cache.map(str::trim).filter(|s| !s.is_empty()) {
        Some(open_cache_sync_at(path)?)
    } else {
        let mut found = None;
        for candidate in BUILDER_CACHE_CANDIDATE_PATHS {
            if let Ok(disk) = open_cache_sync_at(candidate) {
                found = Some(disk);
                break;
            }
        }
        found
    };

    let toolchain = if is_disabled_volume_arg(explicit_toolchain) {
        None
    } else if let Some(path) = explicit_toolchain.map(str::trim).filter(|s| !s.is_empty()) {
        Some(open_toolchain_at(path)?)
    } else {
        let mut found = None;
        for candidate in BUILDER_TOOLCHAIN_CANDIDATE_PATHS {
            if let Ok(file) = open_toolchain_at(candidate) {
                found = Some(file);
                break;
            }
        }
        found
    };

    Ok(BuilderAttachments { cache, toolchain })
}

pub struct ProbedVolume {
    pub available: bool,
    pub path: &'static str,
    pub bytes: u64,
    pub writable: bool,
    pub extents: usize,
    pub note: &'static str,
}

impl ProbedVolume {
    pub fn as_view(&self) -> BuilderVolumeStatusView<'_> {
        BuilderVolumeStatusView {
            available: self.available,
            path: self.path,
            bytes: self.bytes,
            writable: self.writable,
            extents: self.extents,
            note: self.note,
        }
    }
}

pub fn probe_scratch_cache_status() -> ProbedVolume {
    for candidate in BUILDER_CACHE_CANDIDATE_PATHS {
        let Ok(mut file) = ext4::OpenFile::open(candidate) else {
            continue;
        };
        let aligned_len = file.size() & !4095u64;
        if !(BUILDER_CACHE_MIN_BYTES..=BUILDER_CACHE_MAX_BYTES).contains(&aligned_len) {
            return ProbedVolume {
                available: false,
                path: candidate,
                bytes: file.size(),
                writable: true,
                extents: 0,
                note: "image size outside supported 4 MiB..64 GiB range",
            };
        }
        match file.verified_nvme_extents(aligned_len) {
            Ok((disk_idx, sector_size, extents)) => {
                if let Ok(map) = BuilderExtentMap::new(disk_idx, sector_size, aligned_len, extents)
                {
                    return ProbedVolume {
                        available: true,
                        path: candidate,
                        bytes: map.byte_len(),
                        writable: true,
                        extents: map.extent_count(),
                        note: "persistent writable ext4 cache ready",
                    };
                }
            }
            Err(why) => {
                return ProbedVolume {
                    available: false,
                    path: candidate,
                    bytes: aligned_len,
                    writable: true,
                    extents: 0,
                    note: why,
                };
            }
        }
    }
    ProbedVolume {
        available: false,
        path: "",
        bytes: 0,
        writable: true,
        extents: 0,
        note: "optional scratch cache not present; using dynamic tmpfs",
    }
}

pub fn probe_offline_toolchain_status() -> ProbedVolume {
    for candidate in BUILDER_TOOLCHAIN_CANDIDATE_PATHS {
        if let Ok(file) = open_toolchain_at(candidate) {
            return ProbedVolume {
                available: true,
                path: candidate,
                bytes: file.size(),
                writable: false,
                extents: 0,
                note: "optional read-only offline toolchain volume ready",
            };
        }
    }
    ProbedVolume {
        available: false,
        path: "",
        bytes: 0,
        writable: false,
        extents: 0,
        note: "optional toolchain volume not present; base ISO runs independently",
    }
}
