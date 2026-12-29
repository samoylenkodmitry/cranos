use super::super::{
    FsKind, LEASES, Look, NamedVolumes, String, Vec, WindowsDisk, disk_look, look_later, nvme,
    write_disk_fallback_name_into,
};
use super::identities::{
    init_volume_identities, poll_pending_identities_save, queue_volume_identities_save,
};

pub(in crate::storage_bridge) struct DiskLook {
    disk: usize,
    found: Look,
    windows: Vec<(u64, WindowsDisk)>,
}

fn look_at(disk: usize, with_windows: bool) -> DiskLook {
    let found = crate::block::disk_info(disk).map_or(
        Look {
            parts: Vec::new(),
            memory: None,
        },
        |info| {
            let size = info.total_sectors.saturating_mul(info.sector_size as u64);
            let read = |at, bytes: &mut [u8]| crate::block::read_bytes(disk, at, bytes).is_ok();
            disk_look::look(
                crate::boot_slots::hibernate_location(),
                info.sector_size,
                size,
                read,
            )
        },
    );
    let mut windows = Vec::new();
    if with_windows && crate::block::is_writable(disk) {
        for (part, probe) in &found.parts {
            if probe.kind() == FsKind::Ntfs {
                windows.push((
                    part.byte_start,
                    crate::ntfs::windows_disk(disk, part.part_num, part.byte_start),
                ));
            }
        }
    }
    DiskLook {
        disk,
        found,
        windows,
    }
}

pub(in crate::storage_bridge) async fn look_or_silence(disk: usize) -> Option<DiskLook> {
    if nvme::is_silent(disk) {
        return None;
    }
    let look = look_later(|| look_at(disk, true)).await;
    (!nvme::is_silent(disk)).then_some(look)
}

/// Looks at the disks in the computer after the power-on. A disk without an answer gives no partitions. Returns the
/// newly named ext4, NTFS, and exFAT volumes so kernel direct readers use the exact same numbering as `storage-service`.
/// [`crate::sticks`] does the same for USB sticks, because they come and go.
pub fn refresh_partitions() -> NamedVolumes {
    init_volume_identities();
    poll_pending_identities_save();
    let count = crate::block::inside_count();
    let mut looks = Vec::with_capacity(count);
    for disk in 0..count {
        let look = look_at(disk, false);
        if !nvme::is_silent(look.disk) {
            looks.push(look);
        }
    }
    let named = take_looks(looks);
    queue_volume_identities_save();
    named
}

/// The first number that no ext4 volume of the computer has. `None`: a disk gave no answer yet, and its volumes can
/// need the next numbers.
pub fn free_ext4_number() -> Option<usize> {
    let leases = LEASES.lock();
    let number = leases.free_number(FsKind::Ext4);
    number.filter(|_| leases.unknown_disk(crate::block::inside_count()).is_none())
}

/// The first number that no exFAT volume of the computer has. `None`: an internal disk gave no answer yet.
pub fn free_exfat_number() -> Option<usize> {
    let leases = LEASES.lock();
    let number = leases.free_number(FsKind::Exfat);
    number.filter(|_| leases.unknown_disk(crate::block::inside_count()).is_none())
}

/// Safe starting index for removable USB exFAT volumes when an internal disk is still silent so
/// USB/Ventoy scanning never collides with low internal `exfat0..15` numbers.
pub fn safe_usb_exfat_start() -> usize {
    LEASES
        .lock()
        .free_number(FsKind::Exfat)
        .unwrap_or(0)
        .max(16)
}

pub(in crate::storage_bridge) fn take_looks(looks: Vec<DiskLook>) -> NamedVolumes {
    let identities = crate::block::inside_identities();
    let mut guard = LEASES.lock();
    let mut named = NamedVolumes::default();
    for DiskLook { disk, found, .. } in &looks {
        if let Some(info) = crate::block::disk_info(*disk) {
            let (disk_id, unique_serial) = identities
                .get(*disk)
                .map(|(id, unique)| (id.clone(), *unique))
                .unwrap_or_else(|| (crate::block::disk_identity(*disk), false));
            named.extend(guard.name_volumes_with_identity(
                *disk,
                &disk_id,
                unique_serial,
                found,
                info.sector_size,
                crate::block::is_writable(*disk),
            ));
        }
    }
    for look in looks {
        for (vol, state) in guard.looked_at(look.disk, look.found.memory, &look.windows) {
            crate::kprintln!("[storage] {vol} is {state:?}, so the service only reads there");
        }
    }
    named
}

pub(in crate::storage_bridge) fn disk_name(disk: usize) -> String {
    let model = nvme::disk_info(disk).map(|info| String::from(info.model.trim()));
    model.filter(|model| !model.is_empty()).unwrap_or_else(|| {
        let mut out = String::new();
        write_disk_fallback_name_into(disk, &mut out);
        out
    })
}

pub(in crate::storage_bridge) fn look_for_linux() {
    let places = crate::block::not_started_places();
    let (is_new, closed) = {
        let mut leases = LEASES.lock();
        let (variable, disks) = (
            crate::boot_slots::hibernate_location(),
            crate::block::inside_count(),
        );
        (
            leases.look_for_linux_places(variable, disks, &places),
            leases.closed,
        )
    };
    if let (true, Some(text)) = (is_new, closed.tell(disk_name)) {
        crate::kprintln!("[storage] {text}");
        crate::zygote_bridge::set_notice(text);
    }
}

/// Reserves a legacy `CRANVOL1` byte range against `StorageLeaseTable` so dual-mount cannot occur.
pub fn claim_legacy_range(
    disk_idx: usize,
    byte_start: u64,
    byte_len: u64,
) -> Result<(), &'static str> {
    LEASES
        .lock()
        .claim_legacy_range(disk_idx, byte_start, byte_len)
}

/// Releases a previously reserved legacy `CRANVOL1` byte range.
pub fn release_legacy_range(disk_idx: usize, byte_start: u64, byte_len: u64) {
    LEASES
        .lock()
        .release_legacy_range(disk_idx, byte_start, byte_len);
}
