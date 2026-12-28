use super::*;

/// Live snapshot of one physical partition tracked by [`StorageLeaseTable`].
#[derive(Clone, Debug)]
pub struct LivePartitionStatus {
    pub vol: String,
    pub fs: String,
    pub disk: usize,
    pub part: usize,
    pub mib: u64,
    pub esp: bool,
    pub owner: &'static str,
    pub rw: bool,
}

/// Live snapshot of the isolated multi-FS `storage-service` and the partitions of the disks in the
/// computer. A USB stick is not in it, because no home and no image of a program lies there.
#[derive(Clone, Debug)]
pub struct StorageServiceSnapshot {
    pub state: &'static str,
    #[expect(dead_code)]
    pub generation: u64,
    pub partitions: Vec<LivePartitionStatus>,
}

pub(super) fn service_state_label(service: &Service) -> (&'static str, u64) {
    let generation = service.generation();
    let state = if generation != 0
        && (service.is_stopping() || service.eject_received() || service.is_ejecting())
    {
        "unmounting"
    } else if service.is_ready() {
        "ready"
    } else if generation != 0 {
        "starting"
    } else {
        "stopped"
    };
    (state, generation)
}

pub(super) fn collect_partitions(include_sticks: bool) -> Vec<LivePartitionStatus> {
    let snap = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(snap.len());
    for (desc, owner) in snap {
        if !include_sticks && sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(owner);
        out.push(LivePartitionStatus {
            vol: desc.vol_name,
            fs: String::from(desc.fs_kind.label()),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        });
    }
    out
}

/// Captures a structured snapshot of `storage-service` state and every partition of the disks in the
/// computer.
pub fn snapshot_status() -> StorageServiceSnapshot {
    let (state, generation) = service_state_label(main_service());
    StorageServiceSnapshot {
        state,
        generation,
        partitions: collect_partitions(false),
    }
}

/// Every partition, also those of USB sticks.
pub fn partitions() -> Vec<LivePartitionStatus> {
    collect_partitions(true)
}

/// Starts the service one time after a power-on, before the first click. A computer without a program for
/// it keeps its disks closed. The store of the closed programs opens first, because the service would have
/// to give it the place of its file.
pub fn start_early() {
    static WAITS: AtomicBool = AtomicBool::new(true);
    if !WAITS.load(Ordering::Relaxed)
        || !crate::live_window::catalog()
            .iter()
            .any(cranos_runtime::linux_app::Entry::writes_to_folders)
        || !crate::vm_snapshot_store::has_answered()
    {
        return;
    }
    WAITS.store(false, Ordering::Relaxed);
    if main_service().generation() == 0
        && let Err(why) = crate::tools::start_storage_service_vm()
    {
        crate::kprintln!("[storage-service] no early start: {why}");
    }
}

/// Ensures `storage-service` is booted and ready to serve `VFS2` RPCs, starting it on demand.
pub async fn ensure_service_ready() -> Result<(), String> {
    if is_service_ready() {
        return Ok(());
    }
    let service = main_service();
    if service.generation() == 0 {
        crate::tools::start_storage_service_vm()?;
    }
    let deadline_ns = crate::cpu::now_nanos().saturating_add(25_000_000_000);
    loop {
        service.pump();
        if is_service_ready() {
            return Ok(());
        }
        if !crate::tools::is_storage_service_running() && service.generation() == 0 {
            return Err(String::from("storage-service exited before becoming ready"));
        }
        if crate::cpu::now_nanos() >= deadline_ns {
            return Err(String::from("timed out waiting for storage-service"));
        }
        cranos_runtime::checkpoint().await;
    }
}

/// Recursively creates every directory component in `service_path` (e.g. `/vol0/cranos/homes/chrome`)
/// on a writable partition mounted inside `storage-service`, yielding on BSP while waiting.
pub async fn ensure_dir_all(vol_name: &str, service_path: &str) -> Result<(), String> {
    let trimmed = service_path.trim_end_matches('/');
    let mut parts = trimmed.split('/').filter(|s| !s.is_empty());
    let Some(vol_seg) = parts.next() else {
        return Err(String::from("empty service directory path"));
    };
    let mut cur = String::with_capacity(trimmed.len() + 1);
    cur.push('/');
    cur.push_str(vol_seg);
    for seg in parts {
        cur.push('/');
        cur.push_str(seg);
        let rep = execute_vfs2_rpc_async(
            vol_name,
            true,
            OP_MKDIR,
            0o755,
            0,
            0,
            0,
            cur.as_bytes().to_vec(),
        )
        .await
        .map_err(|st| {
            let mut msg = String::new();
            write_storage_mkdir_err_into(&cur, st, &mut msg);
            msg
        })?;
        if rep.status != STATUS_OK && rep.status != STATUS_EEXIST {
            let mut msg = String::new();
            write_storage_mkdir_err_into(&cur, rep.status, &mut msg);
            return Err(msg);
        }
    }
    Ok(())
}

pub(super) fn parse_live_service_target_into(
    host_path: &str,
    svc_path: &mut String,
) -> Option<(usize, bool)> {
    let vol_len = normalize_service_host_path_into(host_path, svc_path).ok()?;
    let (vol_slice, _) = split_normalized_service_path(svc_path, vol_len)?;
    let (_, rw) = active_service_vol(vol_slice)?;
    Some((vol_len, rw))
}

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

/// Writes a small file of CranOS in place. No draft stays beside it when the caller stops early. The file can then be
/// empty or hold a part of the text, so its reader must check it. `file` is a path in the storage service.
pub async fn write_in_place(vol: &str, file: &str, text: &str) -> Result<(), String> {
    let made = execute_vfs2_rpc_async(
        vol,
        true,
        OP_CREATE,
        0,
        0o644,
        document::O_TRUNC,
        0,
        file.as_bytes().to_vec(),
    )
    .await;
    checked(OP_CREATE, made)?;
    let mut payload = Vec::with_capacity(file.len().saturating_add(text.len()));
    payload.extend_from_slice(file.as_bytes());
    payload.extend_from_slice(text.as_bytes());
    let written =
        execute_vfs2_rpc_async(vol, true, OP_WRITE, 0, 0, file.len() as u32, 0, payload).await;
    if checked(OP_WRITE, written)?.arg0 != text.len() as u64 {
        return Err(String::from("the volume is full"));
    }
    Ok(())
}

/// Writes a whole text file. After a failure or a loss of power the path has its old or its new text. A new path has
/// its whole text, or it does not exist. On ext4 a loss of power soon after the answer can bring the old state back.
pub async fn write_text(path: String, text: String) -> Result<String, String> {
    let mut file = String::with_capacity(path.len().saturating_add(4));
    let (vol_len, _) = parse_live_service_target_into(&path, &mut file)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (vol, _) = split_normalized_service_path(&file, vol_len)
        .ok_or("path is not on a partition mounted by storage-service")?;
    let (base, draft) =
        document::beside(&file, crate::cpu::now_nanos()).ok_or("the path has no file name")?;
    let most = MAX_VFS_BULK_PAYLOAD_BYTES.saturating_sub(draft.len());
    if text.len() > most {
        let mut msg = String::new();
        write_storage_text_limit_err_into(text.len(), most, &mut msg);
        return Err(msg);
    }
    let (base, len) = (base as u32, draft.len() as u32);
    let ask = async |op, arg1, aux0, aux1, payload: Vec<u8>| {
        checked(
            op,
            execute_vfs2_rpc_async(vol, true, op, 0, arg1, aux0, aux1, payload).await,
        )
    };
    ask(
        OP_CREATE,
        0o644,
        document::O_EXCL,
        base,
        draft.as_bytes().to_vec(),
    )
    .await?;
    let saved = async {
        let mut write_pay = Vec::with_capacity(draft.len() + text.len());
        write_pay.extend_from_slice(draft.as_bytes());
        write_pay.extend_from_slice(text.as_bytes());
        let written = ask(OP_WRITE, 0, len, base, write_pay).await?.arg0;
        if written != text.len() as u64 {
            let mut msg = String::new();
            write_storage_short_write_err_into(written, text.len(), &mut msg);
            return Err(msg);
        }
        let mut replace_pay = Vec::with_capacity(draft.len() + file.len());
        replace_pay.extend_from_slice(draft.as_bytes());
        replace_pay.extend_from_slice(file.as_bytes());
        ask(
            OP_REPLACE,
            REPLACE_LATER,
            len,
            base | base << 16,
            replace_pay,
        )
        .await
    };
    if let Err(why) = saved.await {
        let _ = ask(OP_UNLINK, 0, 0, base, draft.into_bytes()).await;
        return Err(why);
    }
    let mut out = String::new();
    write_host_vfs_written_json_into(vol, text.len(), &mut out);
    Ok(out)
}

/// A folder that a guest filled. A name in it can be a link, so no request here follows one.
pub struct GuestFolder {
    pub(super) vol: String,
    pub(super) path: String,
}

impl GuestFolder {
    /// `path` is a service path, like `/vol0/cranos/images/job-1`.
    pub fn new(vol: &str, path: String) -> Self {
        Self {
            vol: String::from(vol),
            path,
        }
    }

    pub(super) async fn call(
        &self,
        op: u16,
        below: &str,
        arg0: u64,
        arg1: u32,
    ) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::with_capacity(self.path.len() + below.len());
        path.extend_from_slice(self.path.as_bytes());
        path.extend_from_slice(below.as_bytes());
        let base = self.path.len() as u32;
        checked(
            op,
            execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await,
        )
    }

    pub(super) async fn call_child(
        &self,
        op: u16,
        child_name: &str,
        arg0: u64,
        arg1: u32,
    ) -> Result<VfsMessage, String> {
        let writes = !matches!(op, OP_STAT | OP_READDIR | OP_READ);
        let mut path = Vec::new();
        build_guest_folder_child_payload_into(&self.path, child_name, &mut path);
        let base = self.path.len() as u32;
        checked(
            op,
            execute_vfs2_rpc_async(&self.vol, writes, op, arg0, arg1, 0, base, path).await,
        )
    }

    /// Reads a text file of at most `max` bytes.
    pub async fn read_text(&self, name: &str, max: u32) -> Result<String, String> {
        let bytes = self.call_child(OP_READ, name, 0, max + 1).await?.payload;
        if bytes.len() > max as usize {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is too long", &mut msg);
            return Err(msg);
        }
        String::from_utf8(bytes).map_err(|_| {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a text", &mut msg);
            msg
        })
    }

    /// Moves the regular file `name` to the service path `dst` on the same volume. The data is on the
    /// disk before the move, so a power loss leaves the old or the new file at `dst`.
    pub async fn publish(&self, name: &str, dst: &str) -> Result<(), String> {
        const TYPE: u32 = 0o170000;
        const REGULAR: u32 = 0o100000;
        if self.call_child(OP_STAT, name, 0, 0).await?.aux0 & TYPE != REGULAR {
            let mut msg = String::new();
            write_storage_text_parts_into("", name, " is not a file", &mut msg);
            return Err(msg);
        }
        self.call_child(OP_FSYNC, name, 0, 0).await?;
        let mut paths = Vec::new();
        let src_len = build_guest_folder_rename_payload_into(&self.path, name, dst, &mut paths);
        // The base of the first path is in the low half. The host chose the second path.
        let (len, base) = (src_len as u32, self.path.len() as u32);
        checked(
            OP_RENAME,
            execute_vfs2_rpc_async(&self.vol, true, OP_RENAME, 0, 0, len, base, paths).await,
        )?;
        let parent = dst.rsplit_once('/').map_or("", |(parent, _)| parent);
        // The move changes both folders in one step of the ext4 journal.
        let synced = execute_vfs2_rpc_async(
            &self.vol,
            true,
            OP_FSYNC,
            0,
            0,
            0,
            0,
            parent.as_bytes().to_vec(),
        );
        checked(OP_FSYNC, synced.await)
            .map(|_| ())
            .map_err(|error| {
                let mut msg = String::new();
                write_storage_publish_fsync_err_into(name, &error, &mut msg);
                msg
            })
    }

    /// Removes the folder and at most `budget` entries in it.
    pub async fn remove(&self, budget: usize) -> Result<(), String> {
        let mut left = budget;
        let mut open = alloc::vec![String::new()];
        let mut child_path = String::with_capacity(64);
        while !open.is_empty() {
            let list = {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_READDIR, folder, 0, MAX_VFS_BULK_PAYLOAD_BYTES as u32)
                    .await?
            };
            if !validate_readdir_page(&list.payload) {
                return Err(String::from("the storage service sent a broken list"));
            }
            let mut last_dir: Option<&str> = None;
            let prefix_len = {
                let folder = open[open.len() - 1].as_str();
                child_path.clear();
                child_path.push_str(folder);
                child_path.push('/');
                child_path.len()
            };
            for entry in iter_readdir_page(&list.payload) {
                if entry.is_dir {
                    last_dir = Some(entry.name);
                    continue;
                }
                child_path.truncate(prefix_len);
                child_path.push_str(entry.name);
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                self.call(OP_UNLINK, &child_path, 0, 0).await?;
            }
            if let Some(dir_name) = last_dir {
                left = left.checked_sub(1).ok_or("the folder has too many files")?;
                let mut next = String::new();
                write_guest_folder_child_rel_into(
                    open[open.len() - 1].as_str(),
                    dir_name,
                    &mut next,
                );
                open.push(next);
            } else if list.arg1 == 0 {
                let folder = open[open.len() - 1].as_str();
                self.call(OP_RMDIR, folder, 0, 0).await?;
                open.pop();
            }
        }
        Ok(())
    }
}

pub(super) fn checked(op: u16, reply: Result<VfsMessage, i16>) -> Result<VfsMessage, String> {
    match reply {
        Ok(reply) if reply.status == STATUS_OK => Ok(reply),
        Ok(VfsMessage { status, .. }) | Err(status) => {
            let mut msg = String::new();
            write_storage_request_err_into(op, status, &mut msg);
            Err(msg)
        }
    }
}

pub(crate) fn status_json() -> String {
    let (state, generation) = service_state_label(main_service());
    let (snap, closed_val, ack_disks) = {
        let leases = LEASES.lock();
        (
            leases.snapshot(),
            leases.closed,
            leases.acknowledged_faulted_disks().to_vec(),
        )
    };
    let closed_text = closed_val.tell(disk_name);
    let request = if main_service().disks.has_pending() {
        "disk"
    } else if main_service().disks.has_reply() {
        "guest"
    } else {
        "none"
    };
    let file_requests = crate::svm_smp::direct_vfs::counts_json();
    let saving = crate::last_save::programs();
    let est = 256 + file_requests.len() + snap.len().saturating_mul(112);
    let mut out = String::with_capacity(est);
    let mut views = [StoragePartitionView {
        vol: "",
        fs: "",
        disk: 0,
        part: 0,
        mib: 0,
        esp: false,
        owner: "",
        rw: false,
    }; MAX_STORAGE_PARTITIONS];
    let mut view_len = 0usize;
    let mut overflow: Option<Vec<StoragePartitionView<'_>>> = None;
    for (desc, owner) in &snap {
        if sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(*owner);
        let view = StoragePartitionView {
            vol: &desc.vol_name,
            fs: desc.fs_kind.label(),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        };
        if let Some(vec) = overflow.as_mut() {
            vec.push(view);
        } else if view_len < views.len() {
            views[view_len] = view;
            view_len += 1;
        } else {
            let mut vec = Vec::with_capacity(views.len() + 4);
            vec.extend_from_slice(&views);
            vec.push(view);
            overflow = Some(vec);
        }
    }
    let slice = overflow.as_deref().unwrap_or(&views[..view_len]);
    write_storage_status_json_with_closed(
        &mut out,
        state,
        generation,
        request,
        guests_stay_in_folder(),
        &file_requests,
        &saving,
        slice,
        StorageClosedView {
            reason: closed_text.as_deref(),
            can_allow_writes: closed_val.can_allow_writes_on_other_disks(),
            acknowledged_faulted_disks: &ack_disks,
        },
    );
    out
}
