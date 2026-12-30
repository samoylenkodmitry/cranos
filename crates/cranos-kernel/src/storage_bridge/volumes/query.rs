use super::super::{
    Closed, DirectRead, FsKind, LEASES, Ordering, PartitionDesc, PartitionOwner, String,
    UI_CHANGED, Unsaved, Vec, disk_name, main_service, nvme, parse_live_service_target_into,
    service_with, split_normalized_service_path, sticks, unsaved_files, user_message,
    write_storage_ro_reason_into,
};

/// Returns `Some((generation, rw))` if `vol_name` is actively mounted by `storage-service`.
pub fn active_service_vol(vol_name: &str) -> Option<(u64, bool)> {
    let found = LEASES.lock().active_service_vol(vol_name)?;
    service_with(found.0)?.is_ready().then_some(found)
}

/// The volumes that the running service can write.
pub fn writable_volumes() -> Vec<String> {
    let volumes = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(volumes.len());
    for (disk, owner) in volumes {
        if !disk.is_esp
            && matches!(
                owner,
                PartitionOwner::StorageService {
                    rw: true,
                    mounted: true,
                    ..
                }
            )
        {
            out.push(disk.vol_name);
        }
    }
    out
}

/// If CranOS may go past the service to the disk of a volume.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direct {
    Now,
    /// The service writes its last changes, or it starts again after a crash.
    Later,
    /// The journal of the disk has changes, and no service brings them to their place.
    Never,
}

pub fn direct_read(vol_name: &str) -> Direct {
    match LEASES.lock().direct_read(vol_name) {
        DirectRead::Allowed => Direct::Now,
        DirectRead::AfterUnmount => Direct::Later,
        DirectRead::AfterMount if main_service().back_until_ns.load(Ordering::Acquire) != 0 => {
            Direct::Later
        }
        DirectRead::AfterMount => Direct::Never,
    }
}

/// The service starts again after a crash, so this volume is there in a moment.
pub fn comes_back(vol_name: &str) -> bool {
    let leases = LEASES.lock();
    leases.direct_read(vol_name) == DirectRead::AfterMount
        && main_service().back_until_ns.load(Ordering::Acquire) != 0
}

/// A crash of the service can have taken one of these changes.
pub fn lost_changes(vol_name: &str, unsaved: Unsaved) -> bool {
    unsaved != Unsaved::NONE && LEASES.lock().lost_changes(vol_name, unsaved)
}

pub fn last_crash(vol_name: &str) -> Option<unsaved_files::Time> {
    LEASES.lock().last_crash(vol_name)
}

/// ext4 gets its names to the disk each second. See `storage_svc.c`.
pub fn names_after(vol_name: &str) -> unsaved_files::Time {
    let ext4 = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .is_some_and(|(desc, _)| desc.fs_kind == FsKind::Ext4);
    if ext4 {
        unsaved_files::EXT4_NAMES_AFTER
    } else {
        unsaved_files::WRITTEN_AFTER
    }
}

/// The volumes that the running service mounted, with their file systems.
pub fn service_volumes() -> Vec<(String, FsKind)> {
    let volumes = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(volumes.len());
    for (desc, owner) in volumes {
        if matches!(owner, PartitionOwner::StorageService { mounted: true, .. }) {
            out.push((desc.vol_name, desc.fs_kind));
        }
    }
    out
}

/// The number that the format of this volume gave to it, or nothing. It stays when the disks change
/// their order.
pub fn volume_id(vol_name: &str) -> Vec<u8> {
    LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(desc, _)| desc.volume_id.clone())
        .unwrap_or_default()
}

/// The volume with this number, when the storage service holds it.
pub fn service_vol_with(volume_id: &[u8]) -> Option<String> {
    let parts = LEASES.lock().snapshot();
    let mut found = parts
        .into_iter()
        .map(|(part, _)| part)
        .filter(|part| part.volume_id == volume_id);
    let vol = found.next()?.vol_name;
    // Two copies of one disk have the same number, so nobody knows which one is meant.
    let is_there =
        found.next().is_none() && (active_service_vol(&vol).is_some() || comes_back(&vol));
    is_there.then_some(vol)
}

/// Why nobody may write to a disk: a Linux sleeps there, or nobody can know.
pub fn closed_by_linux() -> Option<&'static str> {
    LEASES.lock().closed.why()
}

/// Current read-only lock state and user-facing explanation (naming the affected disk or PCI place).
pub fn closed_state() -> (Closed, Option<String>) {
    let closed = LEASES.lock().closed;
    (closed, closed.tell(disk_name))
}

/// Explicitly acknowledges currently unreadable or unstarted disks so healthy disks can be
/// remounted read-write without physically unplugging failed hardware.
///
/// Fails closed if an actual hibernated Linux was detected or if an unrefuted UEFI
/// `HibernateLocation` variable is present.
pub fn allow_writes_with_faulted_disk() -> Result<bool, String> {
    let places = crate::block::not_started_places();
    let changed = {
        let mut leases = LEASES.lock();
        leases
            .acknowledge_unreadable_disks(
                crate::boot_slots::hibernate_location(),
                crate::block::inside_count(),
                &places,
            )
            .map_err(String::from)?
    };
    if changed {
        crate::kprintln!(
            "[storage] user acknowledged unreadable/unstarted disk(s); unlocking healthy disks"
        );
        main_service().late_ns.store(0, Ordering::Relaxed);
        UI_CHANGED.store(true, Ordering::Release);
        crate::smp::wake_bsp();
    }
    Ok(changed)
}

/// Returns the registered partition descriptor and current [`cranos_runtime::storage_service::FileMap`]
/// for `vol_name`, refreshing partition discovery once if needed.
pub fn vol_file_map(
    vol_name: &str,
) -> Option<(PartitionDesc, cranos_runtime::storage_service::FileMap)> {
    LEASES.lock().file_map_by_vol(vol_name)
}

/// Why a file of this volume cannot open now, when its disk gives no answer.
pub fn why_silent(vol_name: &str) -> Option<String> {
    let disk_idx = LEASES
        .lock()
        .file_map_by_vol_ref(vol_name)
        .map(|(part, _)| part.disk_idx)?;
    let silent = nvme::is_silent(disk_idx) || main_service().opens_late(disk_idx);
    silent.then(|| user_message::silent_disk(&disk_name(disk_idx)))
}

/// Waits for a short time until the disk of this volume answers and the service opened the volume.
pub async fn disk_answers(vol_name: &str) -> Result<(), String> {
    let limit = crate::cpu::now_nanos().saturating_add(nvme::RECOVERY_WAIT);
    while let Some(why) = why_silent(vol_name) {
        if crate::cpu::now_nanos() >= limit {
            return Err(why);
        }
        cranos_runtime::checkpoint().await;
    }
    Ok(())
}

/// Says why the service cannot write to this volume.
pub fn why_read_only(vol: &str) -> String {
    if let Some(why) = why_silent(vol) {
        return why;
    }
    let leases = LEASES.lock();
    if let Some(why) = leases.closed.tell(disk_name) {
        return why;
    }
    if let Some(why) = leases.closed_by_faulted_disk(vol) {
        return String::from(why);
    }
    if sticks::is_stick(vol) {
        return String::from("CranOS only reads USB sticks.");
    }
    if let Some(why) = leases.closed_by_windows(vol) {
        return String::from(why);
    }
    let mut out = String::new();
    write_storage_ro_reason_into(vol, &mut out);
    out
}

/// Says why a program cannot have its home in this folder, when the service only reads there.
pub fn why_home_is_closed(folder: &str) -> Option<String> {
    let mut svc_path = String::with_capacity(folder.len().saturating_add(4));
    let (vol_len, writes) = parse_live_service_target_into(folder, &mut svc_path)?;
    let (vol, _) = split_normalized_service_path(&svc_path, vol_len)?;
    (!writes).then(|| why_read_only(vol))
}
