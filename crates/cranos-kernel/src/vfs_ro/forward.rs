use alloc::{string::String, vec::Vec};

use cranos_runtime::disk_space::is_full;
use cranos_runtime::document::Change;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    CompactVolName, vfs_pack_two_bases, vfs_stat_reply_flags,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::write_vfs_doc_payload_into;
use cranos_runtime::storage_rpc::{RpcTicket, STATUS_NOT_SENT, VfsMessage};
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::{Time, time};
use cranos_runtime::vfs_bridge::{
    FLAG_ONE_WRITER, FLAG_WRITABLE, OP_CREATE, OP_FALLOCATE, OP_FSYNC, OP_READ, OP_REPLACE,
    OP_RMDIR, OP_STAT, OP_TRUNCATE, OP_UNLINK, OP_WRITE, STATUS_EEXIST, STATUS_EIO, STATUS_OK,
    Vfs2Request,
};

use crate::storage_bridge::comes_back;
use crate::unsaved_files::Touch;

use super::leases::GRANTS;

/// Decoded host reply fields for one `VFS1`/`VFS2` hypercall.
pub struct VfsReply {
    pub op: u16,
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

impl VfsReply {
    pub fn error(op: u16, status: i16) -> Self {
        Self {
            op,
            status,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        }
    }

    fn from_raw(op: u16, res: Result<VfsMessage, i16>) -> Self {
        match res {
            Ok(r) => Self {
                op,
                status: r.status,
                arg0: r.arg0,
                arg1: r.arg1,
                aux0: r.aux0,
                aux1: r.aux1,
                payload: r.payload,
            },
            Err(st) => Self::error(op, st),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum StorageReplyKind {
    Raw,
    Changed,
    Stat { writable: bool, one_writer: bool },
    Read,
}

/// Post-processing context converting a completed `storage-service` reply into a [`VfsReply`].
pub struct PendingStorageReply {
    op: u16,
    kind: StorageReplyKind,
    guest: Binding,
    vol: CompactVolName,
    sent: Time,
    after: Option<AfterStep>,
    save: Option<String>,
}

pub(super) struct AfterStep {
    pub(super) guest: Binding,
    pub(super) grant: u64,
    pub(super) change: Change,
}

impl AfterStep {
    fn run(mut self, op: u16, res: &Result<VfsMessage, i16>) {
        let change = core::mem::replace(&mut self.change, Change::None);
        if change == Change::None {
            return;
        }
        // The lock ends with this function, before the end of `self`.
        let mut guard = GRANTS.lock();
        let session = guard.iter_mut().find(|s| s.id == self.guest);
        if let Some(open) =
            session.and_then(|s| s.documents.iter_mut().find(|d| d.grant == self.grant))
        {
            match res {
                Ok(answer) if answer.status == STATUS_OK => {
                    open.rules
                        .done(change, op == OP_REPLACE && answer.arg0 == 1);
                }
                Ok(answer) if answer.status != STATUS_EEXIST => open.rules.refused(&change),
                // Nobody knows if the volume made the file. The rules keep its name for the cleaning.
                _ => {}
            }
            open.clean();
        }
    }
}

impl Drop for AfterStep {
    fn drop(&mut self) {
        let mut guard = GRANTS.lock();
        let Some(session) = guard.iter_mut().find(|s| s.id == self.guest) else {
            return;
        };
        let Some(at) = session.documents.iter().position(|d| d.grant == self.grant) else {
            return;
        };
        if session.documents[at].rules.ended() {
            session.documents.remove(at).forget();
            crate::documents::tell_end();
        }
    }
}

impl PendingStorageReply {
    /// The service never got the request, so nothing changed.
    pub fn not_sent(&mut self) {
        if let Some(after) = self.after.take() {
            let refusal = VfsMessage {
                status: STATUS_EIO,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: Vec::new(),
            };
            after.run(self.op, &Ok(refusal));
        }
    }

    /// Finalizes a completed `storage-service` RPC result into a guest [`VfsReply`].
    pub fn finish(&mut self, res: Result<VfsMessage, i16>) -> VfsReply {
        if let Some(after) = self.after.take() {
            after.run(self.op, &res);
        }
        let status = res
            .as_ref()
            .map_or_else(|&status| status, |reply| reply.status);
        if is_full(status) {
            crate::disk_space::failed(self.guest, &self.vol);
        }
        if status == STATUS_OK
            && let Some(path) = self.save.take()
        {
            crate::unsaved_files::saved(self.guest, &self.vol, &path, self.sent);
        }
        match self.kind {
            StorageReplyKind::Raw => VfsReply::from_raw(self.op, res),
            // This answer has the time of the file in the usual place.
            StorageReplyKind::Changed if self.op == OP_CREATE => VfsReply {
                payload: self.sent.to_le_bytes().to_vec(),
                ..VfsReply::from_raw(self.op, res)
            },
            StorageReplyKind::Changed => VfsReply {
                aux1: self.sent,
                ..VfsReply::from_raw(self.op, res)
            },
            StorageReplyKind::Stat {
                writable,
                one_writer,
            } => match res {
                Ok(r) if r.status == STATUS_OK => {
                    let flags = vfs_stat_reply_flags(
                        r.arg1,
                        writable,
                        one_writer,
                        FLAG_WRITABLE,
                        FLAG_ONE_WRITER,
                    );
                    VfsReply {
                        op: OP_STAT,
                        status: STATUS_OK,
                        arg0: r.arg0,
                        arg1: flags,
                        aux0: r.aux0,
                        aux1: r.aux1,
                        payload: Vec::new(),
                    }
                }
                Ok(r) => VfsReply::error(OP_STAT, r.status),
                Err(st) => VfsReply::error(OP_STAT, st),
            },
            StorageReplyKind::Read => match res {
                Ok(r) if r.status == STATUS_OK => {
                    let n = r.payload.len() as u64;
                    VfsReply {
                        op: OP_READ,
                        status: STATUS_OK,
                        arg0: n,
                        arg1: 0,
                        aux0: 0,
                        aux1: 0,
                        payload: r.payload,
                    }
                }
                Ok(r) => VfsReply::error(OP_READ, r.status),
                Err(st) => VfsReply::error(OP_READ, st),
            },
        }
    }
}

/// Validated `VFS2` request ready to submit to `storage-service` either synchronously or via the
/// non-blocking pooled broker.
pub struct StorageVfsForward {
    pub(super) vol: CompactVolName,
    pub(super) require_rw: bool,
    pub(super) op: u16,
    pub(super) arg0: u64,
    pub(super) arg1: u32,
    pub(super) aux0: u32,
    pub(super) aux1: u32,
    pub(super) payload: Vec<u8>,
    pub(super) kind: StorageReplyKind,
    pub(super) after: Option<AfterStep>,
    pub(super) touch: Option<Touch>,
}

impl StorageVfsForward {
    /// Submits this request of the guest `id` to the single-owner storage RPC broker without blocking
    /// BSP.
    pub fn submit(self, id: Binding) -> Result<(RpcTicket, PendingStorageReply), i16> {
        self.submit_while(id, None).unwrap_or(Err(STATUS_EIO))
    }

    /// Like [`Self::submit`] for the processor of a guest. Returns `None` without a request when
    /// `go_on` ends the wait for the broker. After [`STATUS_NOT_SENT`] the caller asks again.
    pub fn submit_while(
        self,
        id: Binding,
        go_on: Option<&mut dyn FnMut() -> bool>,
    ) -> Option<Result<(RpcTicket, PendingStorageReply), i16>> {
        let request = VfsMessage {
            status: cranos_runtime::home_mark::origin(id) as i16,
            arg0: self.arg0,
            arg1: self.arg1,
            aux0: self.aux0,
            aux1: self.aux1,
            payload: self.payload,
        };
        let sent = time(crate::cpu::now_nanos());
        let mut result = crate::storage_bridge::submit_while(
            &self.vol,
            self.require_rw,
            self.op,
            request,
            go_on,
        )?;
        // The service ended after the look at the volume.
        if result.is_err() && comes_back(&self.vol) {
            result = Err(STATUS_NOT_SENT);
        }
        if let (Ok(_), Some(touch)) = (&result, &self.touch) {
            crate::unsaved_files::sent(id, &self.vol, touch);
        }
        if result.is_ok() && self.require_rw && self.op != OP_FSYNC {
            crate::last_save::changed(id, &self.vol);
        }
        let save = if let Some(Touch::Saved(path)) = self.touch {
            Some(path)
        } else {
            None
        };
        let mut reply = PendingStorageReply {
            op: self.op,
            kind: self.kind,
            guest: id,
            vol: self.vol,
            sent,
            after: self.after,
            save,
        };
        Some(match result {
            Ok(ticket) => Ok((ticket, reply)),
            Err(status) => {
                reply.not_sent();
                Err(status)
            }
        })
    }

    /// Executes this request synchronously on BSP (used by non-pooled / BSP-sliced guests).
    pub fn execute_sync(self, id: Binding) -> VfsReply {
        let op = self.op;
        match self.submit(id) {
            Ok((ticket, mut pending)) => {
                pending.finish(crate::storage_bridge::wait_for_rpc(ticket))
            }
            Err(STATUS_NOT_SENT) => VfsReply::error(op, STATUS_EIO),
            Err(status) => VfsReply::error(op, status),
        }
    }

    /// Returns the `VFS2` opcode carried by this forward request.
    pub const fn opcode(&self) -> u16 {
        self.op
    }
}

pub(super) fn one_path(req: &Vfs2Request) -> &str {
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

pub(super) fn extra_payload_len(req: &Vfs2Request) -> usize {
    match req {
        Vfs2Request::Write { data, .. } => data.len(),
        Vfs2Request::Symlink { target, .. } => target.len(),
        Vfs2Request::Fallocate { .. } => 8,
        _ => 0,
    }
}

// Builds the request for one file on a volume of `storage-service` from an already-resolved
// path buffer, avoiding extra `String` and write-payload reallocations.
pub(super) fn one_file_from_buf(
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

pub(super) struct DocTarget<'a> {
    pub(super) vol: CompactVolName,
    pub(super) base: u32,
    pub(super) folder: &'a str,
    pub(super) name: Option<&'a str>,
    pub(super) vol_rw: bool,
    pub(super) extra_create_flags: u32,
}

// Builds the request for one document file directly from `&Vfs2Request` without cloning the
// request payload, volume name, intermediate path `String`, or throwaway `Touch` paths.
pub(super) fn one_doc_file_from_ref(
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

// Builds a request for two files on one volume from resolved path buffers.
pub(super) fn two_paths_from_bufs(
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
