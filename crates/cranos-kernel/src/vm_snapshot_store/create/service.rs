use alloc::string::String;

use cranos_runtime::kernel_boot_s3_search_hotpath::build_vfs_vol_root_payload;
use cranos_runtime::snapshot_store_init::{
    STORE_PATH, STORE_REL_PATH, STORE_TMP_PATH, STORE_VOL, StoreInitError, validate_existing_store,
};
use cranos_runtime::storage_service::FileMap;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, FLAG_IS_SYMLINK, OP_STAT, OP_STATFS, OP_UNLINK, STATUS_ENOENT, STATUS_ENOSPC,
    STATUS_EROFS, STATUS_OK, VfsStatFs,
};

use crate::file_claim::{self, FileClaim};
use crate::read_later::read_later;

use super::state::{note_ready, note_unavailable};

pub(in super::super) fn service_owns_vol() -> bool {
    matches!(
        crate::storage_bridge::vol_file_map(STORE_VOL),
        Some((_, FileMap::Service(_)))
    )
}

pub(in super::super) async fn open_via_service() -> Result<Option<(u64, FileClaim)>, &'static str> {
    let Some((partition, map)) = crate::storage_bridge::vol_file_map(STORE_VOL) else {
        return Ok(None);
    };
    if partition.disk_idx >= crate::nvme::disk_count() {
        return Ok(None);
    }
    match map {
        FileMap::Later => Err(file_claim::LATER),
        FileMap::Host => {
            let settled = || crate::ext4::is_settled(partition.disk_idx, partition.byte_start);
            if !read_later(settled).await? {
                return Err(file_claim::NEEDS_SERVICE);
            }
            Ok(None)
        }
        FileMap::ReadOnly => {
            if let Some(why) = crate::storage_bridge::closed_by_linux() {
                note_unavailable(String::from(why), false);
                return Err(why);
            }
            Ok(None)
        }
        FileMap::Service(_) => {
            let reply = crate::storage_bridge::execute_vfs2_rpc_async(
                STORE_VOL,
                false,
                OP_STAT,
                0,
                0,
                0,
                0,
                STORE_PATH.as_bytes().to_vec(),
            )
            .await;
            match reply {
                Ok(msg) if msg.status == STATUS_OK => {
                    let is_dir = (msg.arg1 & FLAG_IS_DIR) != 0;
                    let is_symlink = (msg.arg1 & FLAG_IS_SYMLINK) != 0;
                    match validate_existing_store(is_dir, is_symlink, msg.arg0) {
                        Ok(cap) => {
                            let claim =
                                FileClaim::take_from_service(STORE_VOL, STORE_REL_PATH, cap)
                                    .await?;
                            note_ready(cap);
                            Ok(Some((cap, claim)))
                        }
                        Err(err) => {
                            note_unavailable(err.user_message(), true);
                            Ok(None)
                        }
                    }
                }
                Ok(msg) if msg.status == STATUS_ENOENT => Ok(None),
                Ok(_) | Err(_) => Err(file_claim::LATER),
            }
        }
    }
}

pub(super) async fn unlink_temp_best_effort() {
    let _ = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        true,
        OP_UNLINK,
        0,
        0,
        0,
        0,
        STORE_TMP_PATH.as_bytes().to_vec(),
    )
    .await;
}

pub(in super::super) fn map_write_status(status: i16) -> StoreInitError {
    match status {
        STATUS_ENOSPC => StoreInitError::DiskFull,
        STATUS_EROFS => StoreInitError::ReadOnly {
            reason: crate::storage_bridge::why_read_only(STORE_VOL),
        },
        other => StoreInitError::IoFailed { status: other },
    }
}

pub(in super::super) async fn disk_space() -> Result<(u64, u64), StoreInitError> {
    let vol_root = build_vfs_vol_root_payload(STORE_VOL);
    let statfs_rep = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL, false, OP_STATFS, 0, 0, 0, 0, vol_root,
    )
    .await
    .map_err(|status| StoreInitError::IoFailed { status })?;
    if statfs_rep.status != STATUS_OK {
        return Err(StoreInitError::IoFailed {
            status: statfs_rep.status,
        });
    }
    let statfs = VfsStatFs::from_le_bytes(&statfs_rep.payload)
        .ok_or(StoreInitError::IoFailed { status: -5 })?;
    Ok((
        statfs.bavail.saturating_mul(statfs.bsize),
        statfs.blocks.saturating_mul(statfs.bsize),
    ))
}
