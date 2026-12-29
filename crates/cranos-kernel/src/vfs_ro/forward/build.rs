use alloc::{string::String, vec::Vec};

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{CompactVolName, vfs_pack_two_bases};
use cranos_runtime::vfs_bridge::{
    OP_CREATE, OP_FALLOCATE, OP_FSYNC, OP_RMDIR, OP_TRUNCATE, OP_UNLINK, OP_WRITE, Vfs2Request,
};

use crate::unsaved_files::Touch;

use super::reply::StorageReplyKind;
use super::request::StorageVfsForward;

pub(in crate::vfs_ro) fn one_path(req: &Vfs2Request) -> &str {
    match req {
        Vfs2Request::Stat { path, .. }
        | Vfs2Request::ReadDir { path, .. }
        | Vfs2Request::Read { path, .. }
        | Vfs2Request::Write { path, .. }
        | Vfs2Request::Create { path, .. }
        | Vfs2Request::Mkdir { path, .. }
        | Vfs2Request::Unlink { path }
        | Vfs2Request::Rmdir { path }
        | Vfs2Request::Truncate { path, .. }
        | Vfs2Request::Chmod { path, .. }
        | Vfs2Request::Readlink { path }
        | Vfs2Request::StatFs { path }
        | Vfs2Request::Fsync { path, .. }
        | Vfs2Request::Utimens { path, .. }
        | Vfs2Request::Fallocate { path, .. }
        | Vfs2Request::Symlink {
            link_path: path, ..
        }
        | Vfs2Request::Rename { old_path: path, .. } => path,
    }
}

pub(in crate::vfs_ro) fn extra_payload_len(req: &Vfs2Request) -> usize {
    match req {
        Vfs2Request::Write { data, .. } => data.len(),
        Vfs2Request::Symlink { target, .. } => target.len(),
        Vfs2Request::Fallocate { .. } => 8,
        _ => 0,
    }
}

// Builds the request for one file on a volume of `storage-service` from an already-resolved
// path buffer, avoiding extra `String` and write-payload reallocations.
pub(in crate::vfs_ro) fn one_file_from_buf(
    vol: CompactVolName,
    base: u32,
    path: String,
    req: Vfs2Request,
    writable: bool,
    vol_rw: bool,
    max_pay: usize,
) -> StorageVfsForward {
    let (op, require_rw) = (req.opcode(), req.is_mutating());
    let touch = match op {
        OP_WRITE | OP_TRUNCATE | OP_FALLOCATE => Some(Touch::Changed(path.clone())),
        OP_UNLINK | OP_RMDIR => Some(Touch::Removed(path.clone())),
        OP_FSYNC => Some(Touch::Saved(path.clone())),
        // A new empty file has no content that a crash can take.
        _ => None,
    };
    let changes = op == OP_CREATE || matches!(touch, Some(Touch::Changed(_)));
    let mut kind = if changes {
        StorageReplyKind::Changed
    } else {
        StorageReplyKind::Raw
    };
    let mut payload = path.into_bytes();
    let path_len = payload.len() as u32;
    let (arg0, arg1, aux0) = match req {
        Vfs2Request::Stat { .. } => {
            kind = StorageReplyKind::Stat {
                writable: writable && vol_rw,
                one_writer: false,
            };
            (0, 0, 0)
        }
        Vfs2Request::ReadDir { cursor, .. } => (cursor, max_pay as u32, 0),
        Vfs2Request::Read {
            offset, max_len, ..
        } => {
            kind = StorageReplyKind::Read;
            (offset, (max_len as usize).min(max_pay) as u32, 0)
        }
        Vfs2Request::Readlink { .. } => (0, max_pay as u32, 0),
        Vfs2Request::Write {
            offset,
            flags,
            data,
            ..
        } => {
            payload.reserve_exact(data.len());
            payload.extend_from_slice(&data);
            (offset, flags, path_len)
        }
        Vfs2Request::Create { mode, flags, .. } => (0, mode, flags),
        Vfs2Request::Mkdir { mode, .. } | Vfs2Request::Chmod { mode, .. } => (0, mode, 0),
        Vfs2Request::Truncate { size, .. } => (size, 0, 0),
        Vfs2Request::Utimens {
            mtime_sec,
            mtime_nsec,
            ..
        } => (mtime_sec, mtime_nsec, 0),
        Vfs2Request::Symlink { target, .. } => {
            payload.reserve_exact(target.len());
            payload.extend_from_slice(target.as_bytes());
            (0, 0, path_len)
        }
        Vfs2Request::Fallocate {
            offset, len, mode, ..
        } => {
            payload.reserve_exact(8);
            payload.extend_from_slice(&len.to_le_bytes());
            (offset, mode, path_len)
        }
        Vfs2Request::Unlink { .. }
        | Vfs2Request::Rmdir { .. }
        | Vfs2Request::Fsync { .. }
        | Vfs2Request::StatFs { .. }
        | Vfs2Request::Rename { .. } => (0, 0, 0),
    };
    StorageVfsForward {
        vol,
        require_rw,
        op,
        arg0,
        arg1,
        aux0,
        aux1: base,
        payload,
        kind,
        after: None,
        touch,
    }
}

// Builds a request for two files on one volume from resolved path buffers.
pub(in crate::vfs_ro) fn two_paths_from_bufs(
    op: u16,
    vol: CompactVolName,
    old_base: u32,
    old_path: String,
    new_base: u32,
    new_path: String,
    arg1: u32,
) -> StorageVfsForward {
    let mut payload = Vec::with_capacity(old_path.len() + new_path.len());
    payload.extend_from_slice(old_path.as_bytes());
    let aux0 = payload.len() as u32;
    payload.extend_from_slice(new_path.as_bytes());
    StorageVfsForward {
        vol,
        require_rw: true,
        op,
        arg0: 0,
        arg1,
        aux0,
        aux1: vfs_pack_two_bases(old_base, new_base),
        payload,
        kind: StorageReplyKind::Changed,
        after: None,
        touch: Some(Touch::Moved {
            from: old_path,
            to: new_path,
        }),
    }
}
