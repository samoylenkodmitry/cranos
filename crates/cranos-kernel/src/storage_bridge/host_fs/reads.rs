use super::super::{
    Direct, FLAG_IS_DIR, MAX_VFS_BULK_PAYLOAD_BYTES, OP_READ, OP_READDIR, OP_STAT, STATUS_ENOENT,
    STATUS_OK, String, Vec, copy_str_stack, direct_read, execute_vfs2_rpc, execute_vfs2_rpc_async, iter_readdir_page,
    split_normalized_service_path, vec_into_utf8_lossy, write_storage_status_err_into,
};
use super::lifecycle::{checked, parse_live_service_target_into};

/// Refuses a read of a disk whose last changes are not at their place yet.
pub fn may_read_direct(host_path: &str) -> Result<(), String> {
    let vol = host_path
        .trim()
        .trim_start_matches('/')
        .split([':', '/'])
        .next()
        .unwrap_or_default();
    match direct_read(vol) {
        Direct::Now => Ok(()),
        Direct::Later => Err(String::from(
            "CranOS opens this disk again. Try again in a moment.",
        )),
        Direct::Never => Err(String::from(
            "This disk needs a repair by the storage service, and the service does not run.",
        )),
    }
}

/// Lists a directory live via `storage-service` when `host_path` lives on a service-owned volume.
pub fn try_list_dir_live(host_path: &str) -> Option<Result<Vec<crate::ext4::FsDirEntry>, String>> {
    let mut svc_path = String::with_capacity(host_path.len().saturating_add(4));
    let Some((vol_len, _)) = parse_live_service_target_into(host_path, &mut svc_path) else {
        return may_read_direct(host_path).err().map(Err);
    };
    let (vol, _) = split_normalized_service_path(&svc_path, vol_len)?;
    let mut out = Vec::new();
    let mut cursor = 0u64;
    for _ in 0..64 {
        let rep = match execute_vfs2_rpc(
            vol,
            false,
            OP_READDIR,
            cursor,
            MAX_VFS_BULK_PAYLOAD_BYTES as u32,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        ) {
            Ok(r) => r,
            Err(st) => {
                let mut msg = String::new();
                write_storage_status_err_into(
                    "storage-service readdir failed (",
                    st,
                    ")",
                    &mut msg,
                );
                return Some(Err(msg));
            }
        };
        if rep.status != STATUS_OK {
            let mut msg = String::new();
            write_storage_status_err_into(
                "storage-service readdir status ",
                rep.status,
                "",
                &mut msg,
            );
            return Some(Err(msg));
        }
        for entry in iter_readdir_page(&rep.payload) {
            if !crate::wifi::is_restricted_secret_path(entry.name) {
                out.push(crate::ext4::FsDirEntry {
                    name: String::from(entry.name),
                    inode: 0,
                    is_dir: entry.is_dir,
                    size: entry.size,
                });
            }
        }
        if rep.arg1 == 0 {
            break;
        }
        cursor = rep.arg1 as u64;
    }
    Some(Ok(out))
}

/// Reads UTF-8 text preview live via `storage-service` when `host_path` lives on a service-owned volume.
pub fn try_read_text_live(host_path: &str, max_bytes: usize) -> Option<Result<String, String>> {
    let mut svc_path = String::with_capacity(host_path.len().saturating_add(4));
    let Some((vol_len, _)) = parse_live_service_target_into(host_path, &mut svc_path) else {
        return may_read_direct(host_path).err().map(Err);
    };
    let mut vol_buf = [0u8; 64];
    let mut vol_heap: Option<String> = None;
    let vol_ref = split_normalized_service_path(&svc_path, vol_len)?.0;
    let vol_str = match copy_str_stack(vol_ref, &mut vol_buf) {
        Some(v) => v,
        None => vol_heap.insert(String::from(vol_ref)).as_str(),
    };
    let want = max_bytes.min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
    let rep = match execute_vfs2_rpc(
        vol_str,
        false,
        OP_READ,
        0,
        want,
        0,
        0,
        svc_path.into_bytes(),
    ) {
        Ok(r) => r,
        Err(st) => {
            let mut msg = String::new();
            write_storage_status_err_into("storage-service read failed (", st, ")", &mut msg);
            return Some(Err(msg));
        }
    };
    if rep.status != STATUS_OK {
        let mut msg = String::new();
        write_storage_status_err_into("storage-service read status ", rep.status, "", &mut msg);
        return Some(Err(msg));
    }
    Some(Ok(vec_into_utf8_lossy(rep.payload)))
}

/// Reads a part of a file by the storage service and returns it with the size of the file. A new file is there at
/// once, but its place on the disk can follow a minute later. Returns `None` for a volume without the service.
pub fn try_read_bytes_live(
    host_path: &str,
    offset: u64,
    max_bytes: usize,
) -> Option<Result<(Vec<u8>, u64), String>> {
    let mut svc_path = String::with_capacity(host_path.len().saturating_add(4));
    let Some((vol_len, _)) = parse_live_service_target_into(host_path, &mut svc_path) else {
        return may_read_direct(host_path).err().map(Err);
    };
    let vol = split_normalized_service_path(&svc_path, vol_len)?.0;
    let read = || {
        let path = svc_path.as_bytes().to_vec();
        let reply = execute_vfs2_rpc(vol, false, OP_STAT, 0, 0, 0, 0, path);
        if matches!(&reply, Ok(reply) if reply.status == STATUS_ENOENT) {
            return Err(String::from("path not found"));
        }
        let stat = checked(OP_STAT, reply)?;
        if stat.arg1 & FLAG_IS_DIR != 0 {
            return Err(String::from("this is a folder"));
        }
        let total = stat.arg0;
        let mut data = alloc::vec![0; total.saturating_sub(offset).min(max_bytes as u64) as usize];
        let done = read_file_range(vol, &svc_path, offset, &mut data)?;
        data.truncate(done);
        Ok((data, total))
    };
    Some(read())
}

/// Reads an arbitrary byte slice from a file owned by `storage-service` (e.g. a newly installed
/// container `.img` on `/ntfs2/cranos/images/`), chunking across `MAX_VFS_BULK_PAYLOAD_BYTES`.
pub fn read_file_range(
    vol: &str,
    svc_path: &str,
    offset: u64,
    dst: &mut [u8],
) -> Result<usize, &'static str> {
    let mut done = 0usize;
    while done < dst.len() {
        let want = (dst.len() - done).min(MAX_VFS_BULK_PAYLOAD_BYTES) as u32;
        let rep = execute_vfs2_rpc(
            vol,
            false,
            OP_READ,
            offset.saturating_add(done as u64),
            want,
            0,
            0,
            svc_path.as_bytes().to_vec(),
        )
        .map_err(|_| "storage-service read rpc failed")?;
        if rep.status != STATUS_OK {
            return Err("storage-service read status error");
        }
        if rep.payload.is_empty() {
            break;
        }
        let take = rep.payload.len().min(dst.len() - done);
        dst[done..done + take].copy_from_slice(&rep.payload[..take]);
        done += take;
        if take < want as usize {
            break;
        }
    }
    Ok(done)
}

/// Reads a file of the storage service while the desktop goes on. The data ends at the end of the file.
pub async fn read_file_later(
    vol: String,
    path: String,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut data = Vec::new();
    while data.len() < len {
        let want = (len - data.len()).min(MAX_VFS_BULK_PAYLOAD_BYTES);
        let at = offset.saturating_add(data.len() as u64);
        let payload = path.as_bytes().to_vec();
        let reply = execute_vfs2_rpc_async(&vol, false, OP_READ, at, want as u32, 0, 0, payload)
            .await
            .map_err(|_| "storage-service read rpc failed")?;
        if reply.status != STATUS_OK {
            return Err("storage-service read status error");
        }
        let take = reply.payload.len().min(want);
        if take == len {
            // One reply has all bytes, so they need no copy.
            data = reply.payload;
            data.truncate(take);
            break;
        }
        data.reserve_exact((len - data.len()).min(4 * MAX_VFS_BULK_PAYLOAD_BYTES));
        data.extend_from_slice(&reply.payload[..take]);
        if take < want {
            break;
        }
    }
    Ok(data)
}
