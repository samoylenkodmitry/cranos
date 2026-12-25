//! Non-blocking automatic creation and service-backed lookup of `/cranos/snapshots.img`.
//!
//! Creates `/vol0/cranos/snapshots.img` on first use through `storage-service` using real zero
//! writes in 512 KiB chunks (never `OP_FALLOCATE`, which leaves unwritten ext4 extents), periodic
//! `OP_FSYNC`, atomic `OP_RENAME` with `RENAME_NOREPLACE`, and parent-directory `OP_FSYNC`.
//! It never changes an existing file. [`super::grow`] enlarges a small one. Power cuts or full disks
//! leave no torn store behind.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::snapshot_store_init::{
    CreateActivity, CreatePacer, CreateStep, GuestSample, LINUX_O_TRUNC, RENAME_NOREPLACE,
    STORE_DIR, STORE_PATH, STORE_REL_PATH, STORE_TMP_PATH, STORE_VOL, StoreInitError,
    StoreInitPhase, plan_store_size, validate_existing_store,
};
use cranos_runtime::storage_service::FileMap;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, FLAG_IS_SYMLINK, OP_CREATE, OP_FSYNC, OP_RENAME, OP_STAT, OP_STATFS, OP_TRUNCATE,
    OP_UNLINK, OP_WRITE, STATUS_EEXIST, STATUS_ENOENT, STATUS_ENOSPC, STATUS_EROFS, STATUS_OK,
    VfsStatFs,
};

use crate::file_claim::{self, FileClaim};
use crate::read_later::read_later;
use crate::sync::SpinMutex;

type Creator = Pin<Box<dyn Future<Output = ()> + Send>>;

static CREATOR: SpinMutex<Option<Creator>> = SpinMutex::new(None);
static PHASE: SpinMutex<StoreInitPhase> = SpinMutex::new(StoreInitPhase::Idle);
static ACTIVITY: SpinMutex<CreateActivity> = SpinMutex::new(CreateActivity::IdleOrEnding);
static ATTEMPTED: AtomicBool = AtomicBool::new(false);
static ATTEMPTED_GEN: AtomicU64 = AtomicU64::new(0);
static NOTIFIED: AtomicBool = AtomicBool::new(false);
static UI_CHANGED: AtomicBool = AtomicBool::new(false);
static LAST_UI_MIB: AtomicU64 = AtomicU64::new(u64::MAX);

/// Resets creation state (used after disk reset / probe reset).
pub(super) fn reset() {
    *CREATOR.lock() = None;
    *PHASE.lock() = StoreInitPhase::Idle;
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(false, Ordering::Release);
    ATTEMPTED_GEN.store(0, Ordering::Release);
    NOTIFIED.store(false, Ordering::Release);
    UI_CHANGED.store(true, Ordering::Release);
    LAST_UI_MIB.store(u64::MAX, Ordering::Release);
    super::grow::reset();
}

/// Returns true once whenever visible creation state or progress changed for Diagnostics/Storage.
pub fn take_ui_changed() -> bool {
    UI_CHANGED.swap(false, Ordering::AcqRel)
}

fn set_phase(next: StoreInitPhase) {
    let should_notify = {
        let mut cur = PHASE.lock();
        let notify = match (&*cur, &next) {
            (
                StoreInitPhase::Creating { paused: prev_paused, .. },
                StoreInitPhase::Creating { done_bytes, total_bytes, paused },
            ) => {
                let mib = done_bytes >> 20;
                let prev_mib = LAST_UI_MIB.load(Ordering::Acquire);
                let step_hit =
                    prev_mib == u64::MAX || mib.saturating_sub(prev_mib) >= 16 || *done_bytes >= *total_bytes;
                if step_hit || prev_paused != paused {
                    LAST_UI_MIB.store(mib, Ordering::Release);
                    true
                } else {
                    false
                }
            }
            (a, b) => {
                if let StoreInitPhase::Creating { done_bytes, .. } = b {
                    LAST_UI_MIB.store(done_bytes >> 20, Ordering::Release);
                } else {
                    LAST_UI_MIB.store(u64::MAX, Ordering::Release);
                }
                a != b
            }
        };
        *cur = next;
        notify
    };
    if should_notify {
        UI_CHANGED.store(true, Ordering::Release);
    }
}

/// Returns the current lifecycle phase of `/cranos/snapshots.img` initialization.
#[allow(dead_code)] // Read by kernel Settings UI; host tests read status_json.
pub fn phase() -> StoreInitPhase {
    PHASE.lock().clone()
}

/// Returns true while the background creation task is actively running.
pub(super) fn is_running() -> bool {
    CREATOR.lock().is_some()
}

/// Cancels an active creation task (e.g. when Restart Anyway drops pending saves).
pub(super) fn abandon() {
    *CREATOR.lock() = None;
}

/// Returns `(done_mib, total_mib)` while creation is actively writing chunks.
pub(super) fn progress_mib() -> Option<(u64, u64)> {
    match &*PHASE.lock() {
        StoreInitPhase::Creating { done_bytes, total_bytes, .. } => {
            Some((done_bytes >> 20, total_bytes >> 20))
        }
        _ => None,
    }
}

/// Returns the plain-language reason why the store is unavailable, if any.
pub(super) fn unavailable_reason() -> Option<String> {
    match &*PHASE.lock() {
        StoreInitPhase::Unavailable { message } => Some(message.clone()),
        _ => None,
    }
}

/// Records that an existing `/cranos/snapshots.img` was opened with usable `capacity_bytes`.
pub(super) fn note_ready(capacity_bytes: u64) {
    set_phase(StoreInitPhase::Ready { capacity_bytes });
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(false, Ordering::Release);
    NOTIFIED.store(false, Ordering::Release);
}

/// Records that an existing `/cranos/snapshots.img` is smaller than 64 MiB and left untouched.
pub(super) fn note_too_small(size_bytes: u64) {
    if let Err(err) = validate_existing_store(false, false, size_bytes) {
        note_unavailable(err.user_message(), true);
    }
}

/// Records an unavailable reason, logging once and optionally posting a desktop toast notice.
pub(super) fn note_unavailable(message: String, notify_user: bool) {
    let changed = match &*PHASE.lock() {
        StoreInitPhase::Unavailable { message: prev } => prev != &message,
        _ => true,
    };
    set_phase(StoreInitPhase::Unavailable { message: message.clone() });
    *ACTIVITY.lock() = CreateActivity::IdleOrEnding;
    ATTEMPTED.store(true, Ordering::Release);
    if let Some((generation, _)) = crate::storage_bridge::active_service_vol(STORE_VOL) {
        ATTEMPTED_GEN.store(generation, Ordering::Release);
    }
    if changed {
        crate::kprintln!("[vm-snapshot-store] {message}");
    }
    if notify_user && (changed || !NOTIFIED.swap(true, Ordering::AcqRel)) {
        NOTIFIED.store(true, Ordering::Release);
        crate::zygote_bridge::set_notice(message);
    }
}

/// Formats JSON telemetry for `/vm/snapshots` when the store is not mounted yet.
pub(super) fn unmounted_status_json() -> String {
    match &*PHASE.lock() {
        StoreInitPhase::Idle => {
            String::from("{\"mounted\":false,\"state\":\"idle\",\"slots\":[]}")
        }
        StoreInitPhase::Creating { done_bytes, total_bytes, paused } => {
            let activity = ACTIVITY.lock().as_str();
            format!(
                "{{\"mounted\":false,\"state\":\"creating\",\"done_mib\":{},\"total_mib\":{},\"paused\":{paused},\"activity\":\"{activity}\",\"slots\":[]}}",
                done_bytes >> 20,
                total_bytes >> 20,
            )
        }
        StoreInitPhase::Ready { capacity_bytes } => format!(
            "{{\"mounted\":false,\"state\":\"opening\",\"capacity_mib\":{},\"slots\":[]}}",
            capacity_bytes >> 20,
        ),
        StoreInitPhase::Unavailable { message } => format!(
            "{{\"mounted\":false,\"state\":\"unavailable\",\"message\":{message:?},\"slots\":[]}}",
        ),
    }
}

/// Returns true when `vol0` is actively mounted read-write by `storage-service`, so live VFS
/// metadata must take precedence over direct read-only NVMe ext4 reads.
pub(super) fn service_owns_vol() -> bool {
    matches!(
        crate::storage_bridge::vol_file_map(STORE_VOL),
        Some((_, FileMap::Service(_)))
    )
}

/// Checks `vol0` through `storage-service` (or checks ext4 journal state) when direct NVMe ext4
/// lookup did not see `/cranos/snapshots.img`.
///
/// This handles two cases that raw read-only ext4 cannot see without replaying Linux's journal:
/// 1. `/cranos/snapshots.img` was just created by `storage-service` on this boot.
/// 2. Power was cut while `storage-service` held `vol0` mounted, leaving the directory entry in
///    the un-replayed ext4 journal.
pub(super) async fn open_via_service() -> Result<Option<(u64, FileClaim)>, &'static str> {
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

/// Starts non-blocking creation of `/cranos/snapshots.img` on first use.
///
/// Returns `true` if creation is now running (or was already running); returns `false` if this
/// storage-service generation already failed or declined creation.
pub(super) fn start() -> bool {
    if crate::storage_bridge::is_last_eject_active() {
        return false;
    }
    let mut guard = CREATOR.lock();
    if guard.is_some() {
        return true;
    }
    let current_gen = crate::storage_bridge::active_service_vol(STORE_VOL).map_or(0, |(g, _)| g);
    if ATTEMPTED.load(Ordering::Acquire) {
        let prev_gen = ATTEMPTED_GEN.load(Ordering::Acquire);
        if current_gen == 0 || current_gen == prev_gen {
            return false;
        }
        // A newer storage-service session mounted `vol0`; allow one fresh attempt.
        ATTEMPTED.store(false, Ordering::Release);
    }
    ATTEMPTED.store(true, Ordering::Release);
    ATTEMPTED_GEN.store(current_gen, Ordering::Release);
    super::STORE_COMES.store(true, Ordering::Release);
    *guard = Some(Box::pin(run_create()));
    true
}

/// Advances creation by one cooperative step. Returns `true` while creation is still running.
pub(super) fn step() -> bool {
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

/// Ensures `STORE_COMES` is cleared even if the creation future is dropped on reset.
struct RunningGuard;

impl Drop for RunningGuard {
    fn drop(&mut self) {
        super::STORE_COMES.store(false, Ordering::Release);
    }
}

async fn run_create() {
    let _guard = RunningGuard;
    match create_store_file().await {
        Ok(capacity_bytes) => {
            note_ready(capacity_bytes);
            super::NO_FILE.store(false, Ordering::Release);
            super::PREFETCH_DONE.store(false, Ordering::Release);
            super::NEXT_PROBE.store(0, Ordering::Release);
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

async fn unlink_temp_best_effort() {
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

pub(super) fn map_write_status(status: i16) -> StoreInitError {
    match status {
        STATUS_ENOSPC => StoreInitError::DiskFull,
        STATUS_EROFS => StoreInitError::ReadOnly {
            reason: crate::storage_bridge::why_read_only(STORE_VOL),
        },
        other => StoreInitError::IoFailed { status: other },
    }
}

/// The free space for programs and the size of the volume.
pub(super) async fn disk_space() -> Result<(u64, u64), StoreInitError> {
    let vol_root = format!("/{STORE_VOL}");
    let statfs_rep = crate::storage_bridge::execute_vfs2_rpc_async(
        STORE_VOL,
        false,
        OP_STATFS,
        0,
        0,
        0,
        0,
        vol_root.as_bytes().to_vec(),
    )
    .await
    .map_err(|status| StoreInitError::IoFailed { status })?;
    if statfs_rep.status != STATUS_OK {
        return Err(StoreInitError::IoFailed { status: statfs_rep.status });
    }
    let statfs = VfsStatFs::from_le_bytes(&statfs_rep.payload)
        .ok_or(StoreInitError::IoFailed { status: -5 })?;
    Ok((statfs.bavail.saturating_mul(statfs.bsize), statfs.blocks.saturating_mul(statfs.bsize)))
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
    crate::storage_bridge::ensure_service_ready().await.map_err(|_| {
        StoreInitError::ServiceUnavailable {
            reason: String::from(
                "CranOS could not start the storage service to prepare saved program memory.",
            ),
        }
    })?;

    let Some((generation, rw)) = crate::storage_bridge::active_service_vol(STORE_VOL) else {
        return Err(StoreInitError::NoWritableDisk);
    };
    ATTEMPTED_GEN.store(generation, Ordering::Release);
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
        return Err(StoreInitError::IoFailed { status: stat_rep.status });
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

    set_phase(StoreInitPhase::Creating { done_bytes: 0, total_bytes: target_bytes, paused: false });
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
    let mut rename_payload = Vec::with_capacity(STORE_TMP_PATH.len() + STORE_PATH.len());
    rename_payload.extend_from_slice(STORE_TMP_PATH.as_bytes());
    rename_payload.extend_from_slice(STORE_PATH.as_bytes());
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
                return Err(StoreInitError::IoFailed { status: again.status });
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

#[cfg(not(test))]
pub(super) fn guest_samples() -> Vec<GuestSample> {
    crate::live_window::running()
        .into_iter()
        .map(|g| GuestSample { id: (g.id.surface, g.id.instance), open: g.open })
        .collect()
}

#[cfg(test)]
pub(super) fn guest_samples() -> Vec<GuestSample> {
    crate::guest_samples()
}

#[cfg(not(test))]
fn other_guest_running() -> bool {
    crate::svm_uefi::is_running() || crate::svm::has_active_vr_guest()
}

#[cfg(test)]
fn other_guest_running() -> bool {
    false
}

#[cfg(not(test))]
pub(super) fn file_transfer_busy() -> bool {
    crate::file_ops::is_busy()
}

#[cfg(test)]
pub(super) fn file_transfer_busy() -> bool {
    false
}

#[cfg(not(test))]
fn session_is_ending() -> bool {
    crate::session_end::is_active()
}

#[cfg(test)]
fn session_is_ending() -> bool {
    false
}

/// The computer restarts soon, or the disks leave it.
pub(super) fn is_ending() -> bool {
    session_is_ending() || crate::storage_bridge::is_last_eject_active()
}

fn sample_activity(pacer: &mut CreatePacer, now_ns: u64) -> CreateActivity {
    let guests = guest_samples();
    let activity = pacer.classify(
        &guests,
        other_guest_running(),
        file_transfer_busy(),
        session_is_ending(),
        now_ns,
    );
    *ACTIVITY.lock() = activity;
    activity
}

async fn write_zero_blocks(target_bytes: u64) -> Result<(), StoreInitError> {
    let path_bytes = STORE_TMP_PATH.as_bytes();
    let path_len = path_bytes.len() as u32;
    let mut written = 0u64;
    let mut since_sync = 0u64;
    let initial = guest_samples();
    let mut pacer = CreatePacer::with_initial_guests(&initial, crate::cpu::now_nanos());

    loop {
        let now_ns = crate::cpu::now_nanos();
        let activity = sample_activity(&mut pacer, now_ns);
        match pacer.next_step(written, target_bytes, since_sync, activity, now_ns) {
            CreateStep::Pause { wait_ns } => {
                let deferred = activity == CreateActivity::ProgramStarting;
                set_phase(StoreInitPhase::Creating {
                    done_bytes: written,
                    total_bytes: target_bytes,
                    paused: deferred,
                });
                let resume_at = now_ns.saturating_add(wait_ns);
                let mut next_sample = now_ns.saturating_add(50_000_000);
                while crate::cpu::now_nanos() < resume_at {
                    cranos_runtime::checkpoint().await;
                    if session_is_ending() {
                        break;
                    }
                    let now = crate::cpu::now_nanos();
                    if now >= next_sample {
                        next_sample = now.saturating_add(50_000_000);
                        let next_activity = sample_activity(&mut pacer, now);
                        if next_activity == CreateActivity::IdleOrEnding
                            || (deferred && next_activity == CreateActivity::ProgramRunning)
                        {
                            break;
                        }
                    }
                }
            }
            CreateStep::Write { offset, len } => {
                set_phase(StoreInitPhase::Creating {
                    done_bytes: written,
                    total_bytes: target_bytes,
                    paused: false,
                });
                let mut payload = vec![0u8; path_bytes.len() + len];
                payload[..path_bytes.len()].copy_from_slice(path_bytes);
                let rep = crate::storage_bridge::execute_vfs2_rpc_async(
                    STORE_VOL,
                    true,
                    OP_WRITE,
                    offset,
                    0,
                    path_len,
                    0,
                    payload,
                )
                .await
                .map_err(map_write_status)?;
                if rep.status != STATUS_OK {
                    return Err(map_write_status(rep.status));
                }
                if rep.arg0 == 0 || rep.arg0 > len as u64 {
                    return Err(StoreInitError::IoFailed { status: -5 });
                }
                written = written.saturating_add(rep.arg0);
                since_sync = since_sync.saturating_add(rep.arg0);
                pacer.note_io_done(crate::cpu::now_nanos());
                set_phase(StoreInitPhase::Creating {
                    done_bytes: written,
                    total_bytes: target_bytes,
                    paused: false,
                });
            }
            CreateStep::Sync => {
                let rep = crate::storage_bridge::execute_vfs2_rpc_async(
                    STORE_VOL,
                    true,
                    OP_FSYNC,
                    0,
                    0,
                    0,
                    0,
                    STORE_TMP_PATH.as_bytes().to_vec(),
                )
                .await
                .map_err(map_write_status)?;
                if rep.status != STATUS_OK {
                    return Err(map_write_status(rep.status));
                }
                since_sync = 0;
                pacer.note_io_done(crate::cpu::now_nanos());
            }
            CreateStep::Done => return Ok(()),
        }
    }
}
