use alloc::{string::String, sync::Arc};

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{CompactVolName, vfs_path_buf_capacity};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::vfs_needs_lease_snapshot;
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::Unsaved;
use cranos_runtime::vfs_bridge::{
    MAX_VFS_BULK_PAYLOAD_BYTES, OP_CREATE, OP_MKDIR, OP_RENAME, OP_RMDIR, OP_SYMLINK, OP_UNLINK,
    STATUS_EACCES, STATUS_EIO, STATUS_EROFS, ScopedAccess, ScopedVfsTarget, Vfs2Request,
    resolve_scoped_access, resolve_scoped_access_into, resolve_scoped_rename_into,
};

use crate::storage_bridge::{Direct, active_service_vol, comes_back, direct_read, lost_changes};

use super::document::prepare_document_locked;
use super::forward::{
    StorageReplyKind, StorageVfsForward, VfsReply, extra_payload_len, one_file_from_buf, one_path,
    two_paths_from_bufs,
};
use super::host_read::read_on_host;
use super::leases::{GRANTS, SessionSnapshot, is_only_writer};
use super::remembered::prepare_remembered;

/// Dispatch decision for one decoded `VFS2` guest hypercall.
pub enum VfsRpcDispatch {
    /// Completed immediately on host. The answer needed no disk.
    Immediate(VfsReply),
    /// Must be forwarded to `storage-service`.
    StorageService(StorageVfsForward),
    /// Reads a disk with the drivers of the kernel. Only the desktop core may run it.
    Local(LocalRequest),
    /// The drivers of the kernel can read this disk after its unmount. The caller asks again.
    Later { op: u16 },
}

/// A request on the desktop core, after its local work.
pub enum DesktopDispatch {
    Reply(VfsReply),
    StorageService(StorageVfsForward),
    /// See [`VfsRpcDispatch::Later`].
    Later {
        op: u16,
    },
}

impl VfsRpcDispatch {
    /// Reads the disk of a local request. Only the desktop core may call this.
    pub fn run_local(self) -> DesktopDispatch {
        match self {
            Self::Immediate(reply) => DesktopDispatch::Reply(reply),
            Self::Local(request) => request.run(),
            Self::StorageService(forward) => DesktopDispatch::StorageService(forward),
            Self::Later { op } => DesktopDispatch::Later { op },
        }
    }
}

/// Work for the desktop core.
pub struct LocalRequest(Local);

enum Local {
    /// Reads a disk that the storage service does not have.
    Read {
        snap: Option<Arc<SessionSnapshot>>,
        acc: ScopedAccess,
        req: Vfs2Request,
        max_pay: usize,
    },
    /// The guest does not have this file. The person could have opened it in an earlier session.
    /// `status` is the answer when that is not so.
    Remembered {
        guest: Binding,
        op: u16,
        path: String,
        status: i16,
    },
}

impl LocalRequest {
    fn run(self) -> DesktopDispatch {
        match self.0 {
            Local::Read {
                snap,
                acc,
                req,
                max_pay,
            } => DesktopDispatch::Reply(read_on_host(snap.as_deref(), &acc, req, max_pay)),
            Local::Remembered {
                guest,
                op,
                path,
                status,
            } => prepare_remembered(guest, op, &path)
                .unwrap_or_else(|| DesktopDispatch::Reply(VfsReply::error(op, status))),
        }
    }
}

/// Validates and prepares one decoded `VFS2` (or `VFS1`) request against `id`'s scoped lease.
///
/// Each core can call this, because it reads no disk. Virtual folders and errors return
/// [`VfsRpcDispatch::Immediate`], requests for a disk of the kernel [`VfsRpcDispatch::Local`].
/// Requests backed by `storage-service` return [`VfsRpcDispatch::StorageService`] so pooled guests
/// can submit and poll them without blocking BSP.
pub fn prepare_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let (op, unsaved) = (req.opcode(), req.unsaved());
    match prepare_request(id, req, max_payload) {
        VfsRpcDispatch::StorageService(forward) => wait_or_refuse(op, &forward.vol, unsaved)
            .unwrap_or(VfsRpcDispatch::StorageService(forward)),
        dispatch => dispatch,
    }
}

pub(super) fn wait_or_refuse(op: u16, vol: &str, unsaved: Unsaved) -> Option<VfsRpcDispatch> {
    if comes_back(vol) {
        return Some(VfsRpcDispatch::Later { op });
    }
    lost_changes(vol, unsaved).then(|| VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EIO)))
}

fn prepare_request(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsRpcDispatch {
    let op = req.opcode();
    let max_pay = max_payload.min(MAX_VFS_BULK_PAYLOAD_BYTES);

    let mut guard = GRANTS.lock();
    let Some(sess_idx) = guard.iter().position(|s| s.id == id) else {
        return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EACCES));
    };
    if let Some(out) = prepare_document_locked(&mut guard[sess_idx], id, &req, max_pay) {
        return out;
    }

    match req {
        Vfs2Request::Rename {
            old_path,
            new_path,
            flags,
        } => {
            let sess = &guard[sess_idx];
            let mut old_buf = String::with_capacity(old_path.len().saturating_add(32));
            let mut new_buf = String::with_capacity(new_path.len().saturating_add(32));
            match resolve_scoped_rename_into(
                &old_path,
                &new_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut old_buf,
                &mut new_buf,
            ) {
                Ok((old, new)) => {
                    let vol = CompactVolName::from_str_inline(old.vol);
                    let (old_base, new_base) = (old.base, new.base);
                    drop(guard);
                    VfsRpcDispatch::StorageService(two_paths_from_bufs(
                        OP_RENAME, vol, old_base, old_buf, new_base, new_buf, flags,
                    ))
                }
                Err(st) => VfsRpcDispatch::Immediate(VfsReply::error(OP_RENAME, st)),
            }
        }
        req if req.is_mutating() => {
            let sess = &guard[sess_idx];
            let req_path = one_path(&req);
            let mut path_buf = String::with_capacity(vfs_path_buf_capacity(
                req_path.len(),
                extra_payload_len(&req),
            ));
            let meta = match resolve_scoped_access_into(
                req_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut path_buf,
            ) {
                Ok(meta) => meta,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            let slice = match op {
                OP_CREATE | OP_MKDIR | OP_UNLINK | OP_RMDIR | OP_SYMLINK => {
                    meta.entry_slices(&path_buf)
                }
                _ => meta.writable_slices(&path_buf),
            };
            let slice = match slice {
                Ok(slice) => slice,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            let rw_allowed = match active_service_vol(slice.vol) {
                Some((_, true)) => true,
                _ => comes_back(slice.vol),
            };
            if !rw_allowed {
                return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EROFS));
            }
            let vol = CompactVolName::from_str_inline(slice.vol);
            let base = slice.base;
            drop(guard);
            VfsRpcDispatch::StorageService(one_file_from_buf(
                vol, base, path_buf, req, true, true, max_pay,
            ))
        }
        req => {
            let sess = &guard[sess_idx];
            let req_path = one_path(&req);
            // A program that comes back from its saved memory reads an open file without a new look.
            let look_back = |status| match &req {
                Vfs2Request::Stat { path, .. } | Vfs2Request::Read { path, .. }
                    if sess.can_get_back(path) =>
                {
                    VfsRpcDispatch::Local(LocalRequest(Local::Remembered {
                        guest: id,
                        op,
                        path: path.clone(),
                        status,
                    }))
                }
                _ => VfsRpcDispatch::Immediate(VfsReply::error(op, status)),
            };
            let mut path_buf = String::with_capacity(vfs_path_buf_capacity(req_path.len(), 0));
            let meta = match resolve_scoped_access_into(
                req_path,
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
                &mut path_buf,
            ) {
                Ok(meta) => meta,
                Err(status) => return look_back(status),
            };
            if let Some(slice) = meta.service_slices(&path_buf) {
                if let Some((_, vol_rw)) = active_service_vol(slice.vol) {
                    let is_home = matches!(&req, Vfs2Request::Stat { path, .. } if path == "/home");
                    let one_writer = is_home && is_only_writer(&guard, id);
                    let vol = CompactVolName::from_str_inline(slice.vol);
                    let base = slice.base;
                    drop(guard);
                    let mut forward =
                        one_file_from_buf(vol, base, path_buf, req, meta.writable, vol_rw, max_pay);
                    if let StorageReplyKind::Stat { one_writer: ow, .. } = &mut forward.kind {
                        *ow = one_writer;
                    }
                    return VfsRpcDispatch::StorageService(forward);
                }
                let reads_disk = matches!(
                    req,
                    Vfs2Request::ReadDir { .. }
                        | Vfs2Request::Stat { .. }
                        | Vfs2Request::Read { .. }
                );
                if reads_disk {
                    match direct_read(slice.vol) {
                        Direct::Now => {}
                        Direct::Later => return VfsRpcDispatch::Later { op },
                        Direct::Never => {
                            return VfsRpcDispatch::Immediate(VfsReply::error(op, STATUS_EIO));
                        }
                    }
                }
            }
            let acc = match resolve_scoped_access(
                one_path(&req),
                sess.full_ro,
                sess.allow_grants,
                &sess.mounts,
                &sess.grants,
                sess.dir_home.as_ref(),
            ) {
                Ok(acc) => acc,
                Err(st) => return VfsRpcDispatch::Immediate(VfsReply::error(op, st)),
            };
            // The list of a virtual folder reads disks too.
            let reads_disk = match req {
                Vfs2Request::ReadDir { .. } => true,
                Vfs2Request::Stat { .. } | Vfs2Request::Read { .. } => {
                    matches!(acc.target, ScopedVfsTarget::Host(_))
                }
                _ => false,
            };
            let snap = vfs_needs_lease_snapshot(
                matches!(req, Vfs2Request::ReadDir { .. }),
                matches!(acc.target, ScopedVfsTarget::Host(_)),
            )
            .then(|| guard[sess_idx].snapshot_arc());
            drop(guard);
            if reads_disk {
                VfsRpcDispatch::Local(LocalRequest(Local::Read {
                    snap,
                    acc,
                    req,
                    max_pay,
                }))
            } else {
                VfsRpcDispatch::Immediate(read_on_host(snap.as_deref(), &acc, req, max_pay))
            }
        }
    }
}

/// Executes one decoded `VFS2` (or `VFS1`) request synchronously against `id`'s scoped lease.
pub fn handle_rpc_v2(id: Binding, req: Vfs2Request, max_payload: usize) -> VfsReply {
    match prepare_rpc_v2(id, req, max_payload).run_local() {
        DesktopDispatch::Reply(reply) => reply,
        DesktopDispatch::StorageService(fwd) => fwd.execute_sync(id),
        // The desktop core itself runs this guest, so it cannot wait here.
        DesktopDispatch::Later { op } => VfsReply::error(op, STATUS_EIO),
    }
}
