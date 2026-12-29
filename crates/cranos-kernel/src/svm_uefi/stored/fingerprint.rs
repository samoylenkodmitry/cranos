use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    write_disk_no_stamp_err_into, write_stored_guest_proc_mismatch_err_into,
    write_win_snapshot_error_into,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::WinSnapshotSha256;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    disk_rev_tag_path, encode_hex_16_stack, push_own_disk_tag_into, write_disk_rev_tag_into,
};
use cranos_runtime::win_snapshot::{
    TemplateOrigin, WIN_GUEST_LAYOUT_VERSION, WinSnapshotError, WinSourceFingerprint,
};
use cranos_runtime::windows_container::partitions;

use super::super::api::{GuestNetwork, UefiVmLaunchConfig};
use super::super::disks::{DiskSource, GuestDisk, UefiDiskSet};
use super::state::{STORED, StoredGuest, forget};

pub(in crate::svm_uefi) fn source_of(
    firmware_sha256: [u8; 32],
    disk: &UefiDiskSet,
    ram_bytes: usize,
) -> Result<WinSourceFingerprint, String> {
    // A disk that CranOS makes itself can stand behind the disk image.
    let [
        GuestDisk {
            source,
            total_sectors,
            ..
        },
        own @ ..,
    ] = disk.namespaces.as_slice()
    else {
        return Err(String::from("the guest has no disk"));
    };
    let (path, stamp) = match source {
        DiskSource::File { path, file } => (path.as_str(), file.stamp().map_err(String::from)),
        DiskSource::Raw {
            disk_idx,
            hw_identity,
        } => (hw_identity.as_str(), disk_stamp(*disk_idx)),
        DiskSource::Memory { .. } => {
            return Err(String::from("the guest has only disks of CranOS"));
        }
    };
    let mut own_disks = if own.is_empty() {
        String::new()
    } else {
        String::with_capacity(own.len().saturating_mul(80))
    };
    for disk in own {
        let DiskSource::Memory { name, sha256, .. } = &disk.source else {
            return Err(String::from("only a guest with one own disk can be stored"));
        };
        push_own_disk_tag_into(&mut own_disks, name, sha256);
    }
    let stamp = stamp.map_err(|err| {
        let mut msg = String::with_capacity(28 + path.len() + err.len());
        write_disk_no_stamp_err_into(&mut msg, path, &err);
        msg
    })?;
    let mut disk_rev_tag = String::with_capacity(own_disks.len() + path.len() + stamp.len() + 4);
    write_disk_rev_tag_into(&mut disk_rev_tag, &own_disks, path, &stamp);
    Ok(WinSourceFingerprint {
        firmware_sha256,
        disk_rev_tag,
        total_sectors: *total_sectors,
        mem_mib: (ram_bytes >> 20) as u32,
        guest_layout_version: WIN_GUEST_LAYOUT_VERSION,
        // Nobody can prove that a started Windows holds nothing private.
        origin: TemplateOrigin::OwnerPersonalWindows,
    })
}

fn disk_stamp(disk: usize) -> Result<String, String> {
    let mut table = [0; 512];
    let mut first = |sector: u64, to: &mut [u8; 512]| {
        let read = crate::nvme::read_bytes(disk, sector * 512, to).is_ok();
        if sector == 1 {
            table = *to;
        }
        read
    };
    let starts = partitions(&mut first)?;
    let mut hasher = WinSnapshotSha256::new();
    hasher.update(&table);
    for start in starts {
        if let Some(pages) = crate::ntfs::restart_pages(disk, start) {
            hasher.update(&pages);
        }
    }
    let sum = hasher.finalize();
    let head: [u8; 16] = core::array::from_fn(|i| sum[i]);
    let hex = encode_hex_16_stack(&head);
    Ok(String::from(core::str::from_utf8(&hex).unwrap_or("")))
}

pub(in crate::svm_uefi) fn find(
    firmware_sha256: [u8; 32],
    disk: &UefiDiskSet,
    ram_bytes: usize,
    wish: &UefiVmLaunchConfig,
) -> Result<Option<Arc<StoredGuest>>, String> {
    let Some(copy) = STORED.lock().clone() else {
        return Ok(None);
    };
    if copy.agent.is_some() != wish.agent_mode {
        return Err(String::from("only one of them has the agent of CranOS"));
    }
    // The system in the memory has drivers for its cards. A card cannot appear or go.
    if copy.network_card != (wish.network != GuestNetwork::NoCard) {
        return Err(String::from("only one of them has a network card"));
    }
    if wish
        .processors
        .is_some_and(|count| count != copy.processors())
    {
        let mut msg = String::with_capacity(64);
        write_stored_guest_proc_mismatch_err_into(&mut msg, copy.processors());
        return Err(msg);
    }
    let wanted = source_of(firmware_sha256, disk, ram_bytes)?;
    match copy.manifest.source.validate_for_restore(&wanted, false) {
        Ok(()) => {
            copy.starts.fetch_add(1, Ordering::Relaxed);
            Ok(Some(copy))
        }
        Err(why) => {
            // A changed disk never becomes the old one again.
            if matches!(
                why,
                WinSnapshotError::DiskRevisionMismatch | WinSnapshotError::DiskSizeMismatch
            ) && disk_rev_tag_path(&copy.manifest.source.disk_rev_tag)
                == disk_rev_tag_path(&wanted.disk_rev_tag)
            {
                forget();
            }
            let mut msg = String::with_capacity(96);
            write_win_snapshot_error_into(&mut msg, &why);
            Err(msg)
        }
    }
}
