use alloc::string::String;

use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_CANDIDATE_PATHS, BUILDER_TOOLCHAIN_CANDIDATE_PATHS, BUILDER_TOOLCHAIN_MAX_BYTES,
    is_disabled_volume_arg,
};

use crate::svm_mmio::GuestDiskFile;

#[cfg(feature = "wgpu-custom")]
use super::disk::open_cache_sync_at;
use super::disk::{BuilderScratchDisk, open_cache_async_at};

pub(super) fn open_toolchain_at(path: &str) -> Result<GuestDiskFile, String> {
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
                    disk.extent_count()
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
