use super::super::{
    FLAG_IS_DIR, MAX_VFS_BULK_PAYLOAD_BYTES, OP_MKDIR, OP_READDIR, OP_RENAME, OP_RMDIR, OP_STAT,
    OP_STATFS, OP_UNLINK, STATUS_OK, String, Vec, append_host_vfs_readdir_footer_into,
    append_host_vfs_readdir_page_into, copy_str_stack, execute_vfs2_rpc_async,
    split_normalized_service_path, write_host_vfs_path_ok_json_into, write_host_vfs_read_json,
    write_host_vfs_readdir_prefix_into, write_host_vfs_stat_json_into,
    write_host_vfs_statfs_json_into, write_storage_status_err_into, write_storage_text_parts_into,
};
use super::lifecycle::parse_live_service_target_into;
use super::reads::try_read_text_live;

/// Executes one host-initiated POSIX `VFS2` operation (`stat`, `readdir`, `read`, `mkdir`,
/// `rename`, `unlink`, `rmdir`, `statfs`) on a partition mounted by `storage-service`. The desktop goes on.
pub async fn host_vfs_op(
    action: String,
    path: String,
    path2: Option<String>,
) -> Result<String, String> {
    let (action, path) = (action.as_str(), path.as_str());
    let mut svc_path = String::with_capacity(path.len().saturating_add(4));
    let Some((vol_len, rw)) = parse_live_service_target_into(path, &mut svc_path) else {
        return Err(String::from(
            "path is not on a partition mounted by storage-service",
        ));
    };
    let vol_ref = split_normalized_service_path(&svc_path, vol_len)
        .ok_or_else(|| String::from("path is not on a partition mounted by storage-service"))?
        .0;
    let mut vol_buf = [0u8; 64];
    let mut vol_heap: Option<String> = None;
    let vol = match copy_str_stack(vol_ref, &mut vol_buf) {
        Some(v) => v,
        None => vol_heap.insert(String::from(vol_ref)).as_str(),
    };
    let op_failed = |prefix: &str, st: i16| {
        let mut msg = String::new();
        write_storage_status_err_into(prefix, st, ")", &mut msg);
        msg
    };
    let op_status = |prefix: &str, st: i16| {
        let mut msg = String::new();
        write_storage_status_err_into(prefix, st, "", &mut msg);
        msg
    };
    match action {
        "stat" => {
            let rep =
                execute_vfs2_rpc_async(vol, false, OP_STAT, 0, 0, 0, 0, svc_path.into_bytes())
                    .await
                    .map_err(|st| op_failed("stat failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("stat status ", rep.status));
            }
            let is_dir = (rep.arg1 & FLAG_IS_DIR) != 0;
            let mut out = String::new();
            write_host_vfs_stat_json_into(vol, rw, rep.arg0, is_dir, rep.aux0, rep.aux1, &mut out);
            Ok(out)
        }
        "statfs" => {
            let rep =
                execute_vfs2_rpc_async(vol, false, OP_STATFS, 0, 0, 0, 0, svc_path.into_bytes())
                    .await
                    .map_err(|st| op_failed("statfs failed (", st))?;
            if rep.status != STATUS_OK || rep.payload.len() < 48 {
                return Err(op_status("statfs status ", rep.status));
            }
            let rd64 = |off: usize| -> u64 {
                u64::from_le_bytes(rep.payload[off..off + 8].try_into().unwrap_or([0; 8]))
            };
            let blocks = rd64(0);
            let bavail = rd64(16);
            let bsize = rd64(40);
            let mut out = String::new();
            write_host_vfs_statfs_json_into(
                vol,
                rw,
                blocks.saturating_mul(bsize) >> 20,
                bavail.saturating_mul(bsize) >> 20,
                &mut out,
            );
            Ok(out)
        }
        "readdir" => {
            let mut out = String::new();
            write_host_vfs_readdir_prefix_into(&mut out);
            let mut first = true;
            let mut cursor = 0u64;
            for _ in 0..64 {
                let rep = execute_vfs2_rpc_async(
                    vol,
                    false,
                    OP_READDIR,
                    cursor,
                    MAX_VFS_BULK_PAYLOAD_BYTES as u32,
                    0,
                    0,
                    svc_path.as_bytes().to_vec(),
                )
                .await
                .map_err(|st| op_failed("storage-service readdir failed (", st))?;
                if rep.status != STATUS_OK {
                    return Err(op_status("storage-service readdir status ", rep.status));
                }
                append_host_vfs_readdir_page_into(
                    &mut out,
                    &rep.payload,
                    &mut first,
                    crate::wifi::is_restricted_secret_path,
                );
                if rep.arg1 == 0 {
                    break;
                }
                cursor = rep.arg1 as u64;
            }
            append_host_vfs_readdir_footer_into(&mut out, vol, rw);
            Ok(out)
        }
        "read" => {
            let txt = crate::read_later::read_later(|| {
                try_read_text_live(path, MAX_VFS_BULK_PAYLOAD_BYTES)
            })
            .await
            .ok_or_else(|| String::from("volume not owned by storage-service"))??;
            let mut out = String::with_capacity(64 + txt.len());
            write_host_vfs_read_json(&mut out, vol, &txt);
            Ok(out)
        }
        "mkdir" => {
            let rep = execute_vfs2_rpc_async(
                vol,
                true,
                OP_MKDIR,
                0o755,
                0,
                0,
                0,
                svc_path.as_bytes().to_vec(),
            )
            .await
            .map_err(|st| op_failed("mkdir failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("mkdir status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "created", &svc_path, &mut out);
            Ok(out)
        }
        "rename" => {
            let dst = path2.ok_or_else(|| String::from("rename requires 'dst'"))?;
            let mut svc_dst = String::with_capacity(dst.len().saturating_add(4));
            let Some((vol2_len, _)) = parse_live_service_target_into(&dst, &mut svc_dst) else {
                return Err(String::from("rename destination is not on storage-service"));
            };
            let (vol2, _) = split_normalized_service_path(&svc_dst, vol2_len)
                .ok_or_else(|| String::from("rename destination is not on storage-service"))?;
            if vol2 != vol {
                return Err(String::from("cross-volume rename is not supported (EXDEV)"));
            }
            let mut pay = Vec::with_capacity(svc_path.len() + svc_dst.len());
            pay.extend_from_slice(svc_path.as_bytes());
            pay.extend_from_slice(svc_dst.as_bytes());
            let rep =
                execute_vfs2_rpc_async(vol, true, OP_RENAME, 0, 0, svc_path.len() as u32, 0, pay)
                    .await
                    .map_err(|st| op_failed("rename failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("rename status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "dst", &svc_dst, &mut out);
            Ok(out)
        }
        "unlink" => {
            let rep = execute_vfs2_rpc_async(
                vol,
                true,
                OP_UNLINK,
                0,
                0,
                0,
                0,
                svc_path.as_bytes().to_vec(),
            )
            .await
            .map_err(|st| op_failed("unlink failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("unlink status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "removed", &svc_path, &mut out);
            Ok(out)
        }
        "rmdir" => {
            let rep = execute_vfs2_rpc_async(
                vol,
                true,
                OP_RMDIR,
                0,
                0,
                0,
                0,
                svc_path.as_bytes().to_vec(),
            )
            .await
            .map_err(|st| op_failed("rmdir failed (", st))?;
            if rep.status != STATUS_OK {
                return Err(op_status("rmdir status ", rep.status));
            }
            let mut out = String::new();
            write_host_vfs_path_ok_json_into(vol, "removed", &svc_path, &mut out);
            Ok(out)
        }
        other => {
            let mut msg = String::new();
            write_storage_text_parts_into("unknown storage VFS action: ", other, "", &mut msg);
            Err(msg)
        }
    }
}
