use alloc::vec::Vec;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::CompactVolName;
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::write_vfs_doc_payload_into;
use cranos_runtime::vfs_bridge::{OP_CREATE, OP_FALLOCATE, OP_TRUNCATE, OP_WRITE, Vfs2Request};

use crate::unsaved_files::Touch;

use super::build::extra_payload_len;
use super::reply::StorageReplyKind;
use super::request::StorageVfsForward;

pub(in crate::vfs_ro) struct DocTarget<'a> {
    pub(in crate::vfs_ro) vol: CompactVolName,
    pub(in crate::vfs_ro) base: u32,
    pub(in crate::vfs_ro) folder: &'a str,
    pub(in crate::vfs_ro) name: Option<&'a str>,
    pub(in crate::vfs_ro) vol_rw: bool,
    pub(in crate::vfs_ro) extra_create_flags: u32,
}

// Builds the request for one document file directly from `&Vfs2Request` without cloning the
// request payload, volume name, intermediate path `String`, or throwaway `Touch` paths.
pub(in crate::vfs_ro) fn one_doc_file_from_ref(
    target: DocTarget<'_>,
    req: &Vfs2Request,
    max_pay: usize,
    touch: Option<Touch>,
) -> StorageVfsForward {
    let DocTarget {
        vol,
        base,
        folder,
        name,
        vol_rw,
        extra_create_flags,
    } = target;
    let (op, require_rw) = (req.opcode(), req.is_mutating());
    let changes = op == OP_CREATE || matches!(op, OP_WRITE | OP_TRUNCATE | OP_FALLOCATE);
    let mut kind = if changes {
        StorageReplyKind::Changed
    } else {
        StorageReplyKind::Raw
    };
    let path_bytes = folder.len() + name.map_or(0, |n| 1 + n.len());
    let mut payload = Vec::with_capacity(path_bytes + extra_payload_len(req));
    let (arg0, arg1, aux0) = match req {
        Vfs2Request::Stat { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            kind = StorageReplyKind::Stat {
                writable: vol_rw,
                one_writer: false,
            };
            (0, 0, 0)
        }
        Vfs2Request::ReadDir { cursor, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*cursor, max_pay as u32, 0)
        }
        Vfs2Request::Read {
            offset, max_len, ..
        } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            kind = StorageReplyKind::Read;
            (*offset, (*max_len as usize).min(max_pay) as u32, 0)
        }
        Vfs2Request::Readlink { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, max_pay as u32, 0)
        }
        Vfs2Request::Write {
            offset,
            flags,
            data,
            ..
        } => {
            let path_len = write_vfs_doc_payload_into(folder, name, data, &mut payload);
            (*offset, *flags, path_len)
        }
        Vfs2Request::Create { mode, flags, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, *mode, *flags | extra_create_flags)
        }
        Vfs2Request::Mkdir { mode, .. } | Vfs2Request::Chmod { mode, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, *mode, 0)
        }
        Vfs2Request::Truncate { size, .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*size, 0, 0)
        }
        Vfs2Request::Utimens {
            mtime_sec,
            mtime_nsec,
            ..
        } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (*mtime_sec, *mtime_nsec, 0)
        }
        Vfs2Request::Symlink { target, .. } => {
            let path_len =
                write_vfs_doc_payload_into(folder, name, target.as_bytes(), &mut payload);
            (0, 0, path_len)
        }
        Vfs2Request::Fallocate {
            offset, len, mode, ..
        } => {
            let len_bytes = len.to_le_bytes();
            let path_len = write_vfs_doc_payload_into(folder, name, &len_bytes, &mut payload);
            (*offset, *mode, path_len)
        }
        Vfs2Request::Unlink { .. }
        | Vfs2Request::Rmdir { .. }
        | Vfs2Request::Fsync { .. }
        | Vfs2Request::StatFs { .. }
        | Vfs2Request::Rename { .. } => {
            write_vfs_doc_payload_into(folder, name, &[], &mut payload);
            (0, 0, 0)
        }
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
