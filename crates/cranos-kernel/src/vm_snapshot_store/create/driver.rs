use alloc::boxed::Box;
use alloc::string::String;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};

use cranos_runtime::kernel_boot_s3_search_hotpath::build_vfs_rename_payload;
use cranos_runtime::snapshot_store_init::{
    LINUX_O_TRUNC, RENAME_NOREPLACE, STORE_DIR, STORE_PATH, STORE_TMP_PATH, STORE_VOL,
    StoreInitError, StoreInitPhase, plan_store_size, validate_existing_store,
};
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, FLAG_IS_SYMLINK, OP_CREATE, OP_FSYNC, OP_RENAME, OP_STAT, OP_TRUNCATE,
    STATUS_EEXIST, STATUS_ENOENT, STATUS_OK,
};

use crate::file_claim;
use crate::sync::SpinMutex;

use super::service::{disk_space, map_write_status, unlink_temp_best_effort};
use super::state::{claim_attempt, note_ready, note_unavailable, set_attempted_gen, set_phase};
use super::writer::write_zero_blocks;

type Creator = Pin<Box<dyn Future<Output = ()> + Send>>;

static CREATOR: SpinMutex<Option<Creator>> = SpinMutex::new(None);

pub(in super::super) fn is_running() -> bool {
    CREATOR.lock().is_some()
}

pub(in super::super) fn abandon() {
    *CREATOR.lock() = None;
}

pub(in super::super) fn start() -> bool {
    if crate::storage_bridge::is_last_eject_active() {
        return false;
    }
    let mut guard = CREATOR.lock();
    if guard.is_some() {
        return true;
    }
    let current_gen = crate::storage_bridge::active_service_vol(STORE_VOL).map_or(0, |(g, _)| g);
    if !claim_attempt(current_gen) {
        return false;
    }
    super::super::STORE_COMES.store(true, Ordering::Release);
    *guard = Some(Box::pin(run_create()));
    true
}

pub(in super::super) fn step() -> bool {
    let Some(mut job) = CREATOR.lock().take() else {
        return false;
    };
    match job.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => {
            *CREATOR.lock() = Some(job);
            true
        }
        Poll::Ready(()) => false,
    }
}

struct RunningGuard;

impl Drop for RunningGuard {
    fn drop(&mut self) {
        super::super::STORE_COMES.store(false, Ordering::Release);
    }
}

async fn run_create() {
    let _guard = RunningGuard;
    match create_store_file().await {
        Ok(capacity_bytes) => {
            note_ready(capacity_bytes);
            super::super::NO_FILE.store(false, Ordering::Release);
            super::super::PREFETCH_DONE.store(false, Ordering::Release);
            super::super::NEXT_PROBE.store(0, Ordering::Release);
            crate::kprintln!(
                "[vm-snapshot-store] created /cranos/snapshots.img ({} MiB)",
                capacity_bytes >> 20,
            );
        }
        Err(err) => {
            note_unavailable(err.user_message(), true);
        }
    }
}

async fn create_store_file() -> Result<u64, StoreInitError> {
    // 1. Verify an NVMe-backed writable `vol0` partition exists before starting `storage-service`.
    let Some((partition, _)) = crate::storage_bridge::vol_file_map(STORE_VOL) else {
        return Err(StoreInitError::NoWritableDisk);
    };
    if partition.disk_idx >= crate::nvme::disk_count() || !partition.writable_backing {
        return Err(StoreInitError::NoWritableDisk);
    }

    // 2. Ensure `storage-service` is booted and mounted (which also runs `sleeping_linux` detection).
    crate::storage_bridge::ensure_service_ready()
        .await
        .map_err(|_| StoreInitError::ServiceUnavailable {
            reason: String::from(
                "CranOS could not start the storage service to prepare saved program memory.",
            ),
        })?;

    let Some((generation, rw)) = crate::storage_bridge::active_service_vol(STORE_VOL) else {
        return Err(StoreInitError::NoWritableDisk);
    };
    set_attempted_gen(generation);
    if !rw {
        return Err(StoreInitError::ReadOnly {
            reason: crate::storage_bridge::why_read_only(STORE_VOL),
        });
    }
    if !file_claim::service_protects_files() {
        return Err(StoreInitError::ServiceUnavailable {
            reason: String::from(file_claim::TOO_OLD),
        });
    }

    // 3. Never overwrite an existing `/cranos/snapshots.img`.
    let stat_rep = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        false,
        OP_STAT,
        0,
        0,
        0,
        0,
        STORE_PATH.as_bytes().to_vec(),
    )
    .await
    .map_err(|status| StoreInitError::IoFailed { status })?;
    if stat_rep.status == STATUS_OK {
        unlink_temp_best_effort().await;
        let is_dir = (stat_rep.arg1 & FLAG_IS_DIR) != 0;
        let is_symlink = (stat_rep.arg1 & FLAG_IS_SYMLINK) != 0;
        return validate_existing_store(is_dir, is_symlink, stat_rep.arg0);
    }
    if stat_rep.status != STATUS_ENOENT {
        return Err(StoreInitError::IoFailed {
            status: stat_rep.status,
        });
    }

    // 4. Reclaim any abandoned staging file left by an earlier power cut BEFORE checking free space.
    unlink_temp_best_effort().await;

    // 5. Measure real available free space on `vol0` before creating any directory or file.
    let (free_bytes, total_bytes) = disk_space().await?;
    let host_ram_bytes = crate::mem::stats().total_bytes as u64;
    let target_bytes = plan_store_size(free_bytes, total_bytes, host_ram_bytes)?;

    // 6. Ensure `/vol0/cranos` exists now that we know the store fits safely.
    crate::storage_bridge::ensure_dir_all(STORE_VOL, STORE_DIR)
        .await
        .map_err(|_| StoreInitError::IoFailed { status: -5 })?;

    // 7. Create the sibling temporary file and fill it with real zero writes (no holes/fallocate).
    let create_rep = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        true,
        OP_CREATE,
        0,
        0o644,
        LINUX_O_TRUNC,
        0,
        STORE_TMP_PATH.as_bytes().to_vec(),
    )
    .await
    .map_err(map_write_status)?;
    if create_rep.status != STATUS_OK && create_rep.status != STATUS_EEXIST {
        return Err(map_write_status(create_rep.status));
    }
    if create_rep.arg0 != 0 {
        let trunc = crate::storage_bridge::execute_vfs2_rpc_async(
            STORE_VOL,
            true,
            OP_TRUNCATE,
            0,
            0,
            0,
            0,
            STORE_TMP_PATH.as_bytes().to_vec(),
        )
        .await
        .map_err(map_write_status)?;
        if trunc.status != STATUS_OK {
            unlink_temp_best_effort().await;
            return Err(map_write_status(trunc.status));
        }
    }

    set_phase(StoreInitPhase::Creating {
        done_bytes: 0,
        total_bytes: target_bytes,
        paused: false,
    });
    crate::kprintln!(
        "[vm-snapshot-store] creating /cranos/snapshots.img ({} MiB, {} MiB free on vol0)...",
        target_bytes >> 20,
        free_bytes >> 20,
    );

    if let Err(err) = write_zero_blocks(target_bytes).await {
        unlink_temp_best_effort().await;
        return Err(err);
    }

    // 8. Atomically publish `.snapshots.img.tmp` -> `snapshots.img` without ever replacing an
    //    existing file, then fsync the parent directory so the entry survives a power cut.
    let rename_payload = build_vfs_rename_payload(STORE_TMP_PATH, STORE_PATH);
    let rename_rep = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        true,
        OP_RENAME,
        0,
        RENAME_NOREPLACE,
        STORE_TMP_PATH.len() as u32,
        0,
        rename_payload,
    )
    .await;
    match rename_rep {
        Ok(msg) if msg.status == STATUS_OK => {}
        Ok(msg) if msg.status == STATUS_EEXIST => {
            // An existing file appeared concurrently; preserve it and drop our staging copy.
            unlink_temp_best_effort().await;
            let again = crate::storage_bridge::execute_vfs2_rpc_async(
                STORE_VOL,
                false,
                OP_STAT,
                0,
                0,
                0,
                0,
                STORE_PATH.as_bytes().to_vec(),
            )
            .await
            .map_err(|status| StoreInitError::IoFailed { status })?;
            if again.status != STATUS_OK {
                return Err(StoreInitError::IoFailed {
                    status: again.status,
                });
            }
            return validate_existing_store(
                (again.arg1 & FLAG_IS_DIR) != 0,
                (again.arg1 & FLAG_IS_SYMLINK) != 0,
                again.arg0,
            );
        }
        Ok(msg) => {
            unlink_temp_best_effort().await;
            return Err(map_write_status(msg.status));
        }
        Err(status) => {
            unlink_temp_best_effort().await;
            return Err(map_write_status(status));
        }
    }

    let dir_sync = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        true,
        OP_FSYNC,
        0,
        0,
        0,
        0,
        STORE_DIR.as_bytes().to_vec(),
    )
    .await
    .map_err(map_write_status)?;
    if dir_sync.status != STATUS_OK {
        return Err(map_write_status(dir_sync.status));
    }

    Ok(target_bytes)
}
