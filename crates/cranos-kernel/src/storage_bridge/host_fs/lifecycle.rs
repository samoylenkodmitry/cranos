use super::super::{
    AtomicBool, OP_MKDIR, Ordering, STATUS_EEXIST, STATUS_OK, String, VfsMessage,
    active_service_vol, execute_vfs2_rpc_async, is_service_ready, main_service,
    normalize_service_host_path_into, split_normalized_service_path, write_storage_mkdir_err_into,
    write_storage_request_err_into,
};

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

pub(in crate::storage_bridge) fn parse_live_service_target_into(
    host_path: &str,
    svc_path: &mut String,
) -> Option<(usize, bool)> {
    let vol_len = normalize_service_host_path_into(host_path, svc_path).ok()?;
    let (vol_slice, _) = split_normalized_service_path(svc_path, vol_len)?;
    let (_, rw) = active_service_vol(vol_slice)?;
    Some((vol_len, rw))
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
