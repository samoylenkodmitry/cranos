use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::storage_vfs_hotpath::format_vol_name_stack;
use cranos_runtime::unified_vfs::{UnifiedVfsError, UnifiedVfsService, VolumeFsKind, VolumeId};

use crate::sync::SpinMutex;

pub(super) static UNIFIED_VFS: SpinMutex<UnifiedVfsService> =
    SpinMutex::new(UnifiedVfsService::new());

pub(super) fn sync_live_volumes(svc: &mut UnifiedVfsService) {
    let mut buf = [0u8; 24];
    for (idx, mount) in crate::fat32::data_mounts().into_iter().enumerate() {
        let mut label = String::from("CranOS Storage");
        if idx > 0 {
            label.push(' ');
            push_u64(&mut label, (idx + 1) as u64);
        }
        let _ = svc.register_volume(&mount, VolumeFsKind::CranOsStorage, &label, true);
    }
    if crate::fat32::esp_count() > 0 {
        let _ = svc.register_volume("/esp0", VolumeFsKind::BootEsp, "Boot Volume", false);
    }
    for (prefix, count, kind, label, rw) in [
        (
            "vol",
            crate::ext4::volume_count(),
            VolumeFsKind::Ext4,
            "Linux Disk",
            false,
        ),
        (
            "ntfs",
            crate::ntfs::volume_count(),
            VolumeFsKind::Ntfs,
            "Windows Disk",
            false,
        ),
        (
            "exfat",
            crate::exfat::volume_count(),
            VolumeFsKind::Exfat,
            "exFAT Disk",
            false,
        ),
        (
            "iso",
            crate::iso9660::volume_count(),
            VolumeFsKind::Iso9660,
            "ISO Image",
            false,
        ),
    ] {
        for idx in 0..count {
            let mounted = match prefix {
                "vol" => crate::ext4::has_volume(idx),
                "ntfs" => crate::ntfs::has_volume(idx),
                "exfat" => crate::exfat::has_volume(idx),
                _ => true,
            };
            if !mounted {
                continue;
            }
            if let Some(name) = format_vol_name_stack(prefix, idx, &mut buf) {
                let mut root = String::with_capacity(1 + name.len());
                root.push('/');
                root.push_str(name);
                let writable = rw
                    || crate::storage_bridge::active_service_vol(name)
                        .is_some_and(|(_, is_rw)| is_rw);
                let _ = svc.register_volume(&root, kind, label, writable);
            }
        }
    }
    let open_sticks = crate::sticks::open_volumes();
    for stick in &open_sticks {
        let mut root = String::with_capacity(1 + stick.len());
        root.push('/');
        root.push_str(stick);
        let writable =
            crate::storage_bridge::active_service_vol(stick).is_some_and(|(_, is_rw)| is_rw);
        let _ = svc.register_volume(&root, VolumeFsKind::UsbStick, "USB Stick", writable);
    }
    // Automatically mark any previously mounted USB stick removed when unplugged.
    let gone_sticks: Vec<VolumeId> = svc
        .volumes()
        .iter()
        .filter(|v| {
            v.fs_kind == VolumeFsKind::UsbStick
                && v.state == cranos_runtime::unified_vfs::VolumeState::Mounted
                && !open_sticks
                    .iter()
                    .any(|s| v.mount_root.trim_start_matches('/') == s)
        })
        .map(|v| v.id)
        .collect();
    for vid in gone_sticks {
        let _ = svc.hot_remove_volume(vid);
    }
    let _ = svc.register_volume("/ram", VolumeFsKind::Ram, "Memory", false);
}

pub(super) fn push_u64(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0usize;
    while value > 0 {
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i] as char);
    }
}

pub(super) fn resolve_volume_selector(svc: &UnifiedVfsService, sel: &str) -> Option<VolumeId> {
    let trimmed = sel.trim();
    if let Ok(num) = trimmed.parse::<u64>()
        && svc.volume(VolumeId(num)).is_some()
    {
        return Some(VolumeId(num));
    }
    svc.volume_by_root(trimmed).map(|v| v.id)
}

pub(crate) fn volumes_json() -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(512);
    svc.write_volumes_json_into(&mut out);
    ("200 OK", out)
}

pub(crate) fn detach_volume_json(selector: &str) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(192);
    let Some(vid) = resolve_volume_selector(&svc, selector) else {
        UnifiedVfsError::VolumeNotFound.write_json_into(&mut out);
        return (UnifiedVfsError::VolumeNotFound.http_status(), out);
    };
    match svc.hot_remove_volume(vid) {
        Ok(rep) => {
            out.push_str("{\"ok\":true,\"volume_id\":\"");
            push_u64(&mut out, rep.volume_id.0);
            out.push_str("\",\"state\":\"removed\",\"generation\":");
            push_u64(&mut out, rep.new_generation);
            out.push_str(",\"invalidated_handles\":");
            push_u64(&mut out, rep.invalidated_handles as u64);
            out.push_str(",\"cancelled_ops\":");
            push_u64(&mut out, rep.cancelled_ops as u64);
            out.push_str(",\"affected_grants\":");
            push_u64(&mut out, rep.affected_grants as u64);
            out.push_str("}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}
