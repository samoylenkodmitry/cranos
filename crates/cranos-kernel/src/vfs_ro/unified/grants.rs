use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::unified_vfs::{
    GrantId, UnifiedVfsError, VfsAccessRights, VolumeFsKind, write_single_grant_json_into,
};

use super::volumes::{UNIFIED_VFS, push_u64, resolve_volume_selector, sync_live_volumes};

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
