//! Bare-metal kernel host for [`UnifiedVfsService`]: exposes stable opaque volume/file handles,
//! per-view revocable grants, explicit unified VFS mounts (for tools such as `ranger`),
//! in-flight operation cancellation, and hot-removal invalidation across CranOS storage,
//! NTFS, ext4, exFAT, and ISO 9660 volumes.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::storage_vfs_hotpath::format_vol_name_stack;
use cranos_runtime::unified_vfs::{
    GrantId, HandleId, OpId, UnifiedDirEntry, UnifiedVfsBackend, UnifiedVfsError,
    UnifiedVfsService, VfsAccessRights, VolumeFsKind, VolumeId, write_dir_entries_json_into,
    write_handle_json_into, write_single_grant_json_into,
};

use crate::sync::SpinMutex;

struct KernelUnifiedBackend;

impl UnifiedVfsBackend for KernelUnifiedBackend {
    fn list_dir(&mut self, host_path: &str) -> Result<Vec<UnifiedDirEntry>, &'static str> {
        let entries =
            crate::desktop::list_any_dir(host_path).map_err(|_| "directory list failed")?;
        let mut out = Vec::with_capacity(entries.len());
        for e in entries {
            out.push(UnifiedDirEntry {
                name: e.name,
                is_dir: e.is_dir,
                size: e.size,
            });
        }
        Ok(out)
    }

    fn stat_path(&mut self, host_path: &str) -> Result<(bool, u64), &'static str> {
        let trimmed = host_path.trim();
        let norm = trimmed.trim_end_matches('/');
        if norm.split('/').filter(|s| !s.is_empty()).count() <= 1 {
            crate::desktop::list_any_dir(trimmed).map_err(|_| "volume root unavailable")?;
            return Ok((true, 0));
        }
        if let Ok((_, total)) = crate::desktop::read_any_bytes(trimmed, 0) {
            return Ok((false, total));
        }
        if crate::desktop::list_any_dir(trimmed).is_ok() {
            return Ok((true, 0));
        }
        Err("path not found")
    }

    fn read_range(
        &mut self,
        host_path: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), &'static str> {
        let p = host_path.trim();
        let cap = max_bytes.min(4 * 1024 * 1024);
        if p.starts_with("/ntfs") {
            return crate::ntfs::read_file_range(p, offset, cap);
        }
        if p.starts_with("/exfat") {
            return crate::exfat::read_file_range(p, offset, cap);
        }
        if p.starts_with("/iso") {
            return crate::iso9660::read_file_range(p, offset, cap);
        }
        if p.starts_with("/vol") {
            let ext4_path = crate::desktop::normalize_ext4_vol_path(p);
            return crate::ext4::read_file_range(&ext4_path, offset, cap);
        }
        let end = (offset as usize).saturating_add(cap).min(4 * 1024 * 1024);
        let (mut raw, total) =
            crate::desktop::read_any_bytes(p, end.max(1)).map_err(|_| "read failed")?;
        let start = (offset as usize).min(raw.len());
        let slice_end = start.saturating_add(cap).min(raw.len());
        if start == 0 {
            raw.truncate(slice_end);
            Ok((raw, total))
        } else {
            Ok((raw[start..slice_end].to_vec(), total))
        }
    }
}

static UNIFIED_VFS: SpinMutex<UnifiedVfsService> = SpinMutex::new(UnifiedVfsService::new());

fn sync_live_volumes(svc: &mut UnifiedVfsService) {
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

fn push_u64(out: &mut String, mut value: u64) {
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

fn resolve_volume_selector(svc: &UnifiedVfsService, sel: &str) -> Option<VolumeId> {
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

pub(crate) fn list_grants_json() -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(512);
    svc.write_grants_json_into(&mut out);
    ("200 OK", out)
}

pub(crate) fn create_grant_json(
    mode: &str,
    consumer: &str,
    volume_sel: &str,
    rel_path: &str,
    is_dir: bool,
    volumes_csv: &str,
    rights_str: &str,
) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(256);
    let rights = VfsAccessRights::parse(rights_str).unwrap_or(VfsAccessRights::ReadOnly);
    let res = if mode.eq_ignore_ascii_case("unified") {
        let mut vids = Vec::new();
        if volumes_csv.trim().is_empty() {
            for v in svc.volumes() {
                if v.state == cranos_runtime::unified_vfs::VolumeState::Mounted
                    && v.fs_kind != VolumeFsKind::BootEsp
                {
                    vids.push(v.id);
                }
            }
        } else {
            for part in volumes_csv.split(',') {
                let Some(vid) = resolve_volume_selector(&svc, part) else {
                    UnifiedVfsError::VolumeNotFound.write_json_into(&mut out);
                    return (UnifiedVfsError::VolumeNotFound.http_status(), out);
                };
                vids.push(vid);
            }
        }
        svc.create_unified_mount_grant(consumer, &vids, rights)
    } else {
        let Some(vid) = resolve_volume_selector(&svc, volume_sel) else {
            UnifiedVfsError::VolumeNotFound.write_json_into(&mut out);
            return (UnifiedVfsError::VolumeNotFound.http_status(), out);
        };
        svc.create_path_grant(consumer, vid, rel_path, is_dir, rights)
    };
    match res {
        Ok(grant) => {
            out.push_str("{\"ok\":true,\"grant\":");
            write_single_grant_json_into(&mut out, &grant);
            out.push_str("}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn revoke_grant_json(grant_id: u64) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    let mut out = String::with_capacity(192);
    match svc.revoke_grant(GrantId(grant_id)) {
        Ok(rep) => {
            out.push_str("{\"ok\":true,\"revoked\":true,\"grant_id\":\"");
            push_u64(&mut out, rep.grant_id.0);
            out.push_str("\",\"generation\":");
            push_u64(&mut out, rep.new_generation);
            out.push_str(",\"invalidated_handles\":");
            push_u64(&mut out, rep.invalidated_handles as u64);
            out.push_str(",\"cancelled_ops\":");
            push_u64(&mut out, rep.cancelled_ops as u64);
            out.push_str("}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn open_handle_json(
    grant_id: u64,
    consumer: &str,
    virtual_path: &str,
) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.open_handle(&mut backend, GrantId(grant_id), consumer, virtual_path) {
        Ok(handle) => {
            write_handle_json_into(&mut out, &handle);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn list_handle_json(handle_id: u64, consumer: &str) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.list_handle(&mut backend, HandleId(handle_id), consumer) {
        Ok(entries) => {
            write_dir_entries_json_into(&mut out, &entries);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn read_handle_bytes(
    handle_id: u64,
    consumer: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.read_handle(
        &mut backend,
        HandleId(handle_id),
        consumer,
        offset,
        max_bytes,
    )
    .map(|(bytes, _)| bytes)
    .map_err(|err| {
        let mut out = String::with_capacity(160);
        err.write_json_into(&mut out);
        (err.http_status(), out)
    })
}

pub(crate) fn begin_op_json(handle_id: u64, consumer: &str) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut out = String::with_capacity(96);
    match svc.begin_op(HandleId(handle_id), consumer) {
        Ok(op_id) => {
            out.push_str("{\"ok\":true,\"op_id\":\"");
            push_u64(&mut out, op_id.0);
            out.push_str("\"}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn cancel_op_json(op_id: u64) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    let mut out = String::with_capacity(96);
    match svc.cancel_op(OpId(op_id)) {
        Ok(()) => {
            out.push_str("{\"ok\":true,\"cancelled\":true,\"op_id\":\"");
            push_u64(&mut out, op_id);
            out.push_str("\"}\n");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn finish_op_bytes(
    op_id: u64,
    consumer: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.finish_op_read(&mut backend, OpId(op_id), consumer, offset, max_bytes)
        .map(|(bytes, _)| bytes)
        .map_err(|err| {
            let mut out = String::with_capacity(160);
            err.write_json_into(&mut out);
            (err.http_status(), out)
        })
}

pub(crate) fn mount_list_json(
    grant_id: u64,
    consumer: &str,
    mount_path: &str,
) -> (&'static str, String) {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    let mut out = String::with_capacity(256);
    match svc.unified_mount_list(&mut backend, GrantId(grant_id), consumer, mount_path) {
        Ok(entries) => {
            write_dir_entries_json_into(&mut out, &entries);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn mount_read_bytes(
    grant_id: u64,
    consumer: &str,
    mount_path: &str,
    offset: u64,
    max_bytes: usize,
) -> Result<Vec<u8>, (&'static str, String)> {
    let mut svc = UNIFIED_VFS.lock();
    sync_live_volumes(&mut svc);
    let mut backend = KernelUnifiedBackend;
    svc.unified_mount_read(
        &mut backend,
        GrantId(grant_id),
        consumer,
        mount_path,
        offset,
        max_bytes,
    )
    .map(|(bytes, _)| bytes)
    .map_err(|err| {
        let mut out = String::with_capacity(160);
        err.write_json_into(&mut out);
        (err.http_status(), out)
    })
}
