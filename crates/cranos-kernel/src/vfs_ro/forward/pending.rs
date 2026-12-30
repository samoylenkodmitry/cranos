use alloc::{string::String, vec::Vec};

use cranos_runtime::disk_space::is_full;
use cranos_runtime::document::Change;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{CompactVolName, vfs_stat_reply_flags};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::Time;
use cranos_runtime::vfs_bridge::{
    FLAG_ONE_WRITER, FLAG_WRITABLE, OP_CREATE, OP_READ, OP_REPLACE, OP_STAT, STATUS_EEXIST,
    STATUS_EIO, STATUS_OK,
};

use super::super::leases::GRANTS;
use super::reply::{StorageReplyKind, VfsReply};

/// Post-processing context converting a completed `storage-service` reply into a [`VfsReply`].
pub struct PendingStorageReply {
    pub(super) op: u16,
    pub(super) kind: StorageReplyKind,
    pub(super) guest: Binding,
    pub(super) vol: CompactVolName,
    pub(super) sent: Time,
    pub(super) after: Option<AfterStep>,
    pub(super) save: Option<String>,
}

pub(in crate::vfs_ro) struct AfterStep {
    pub(in crate::vfs_ro) guest: Binding,
    pub(in crate::vfs_ro) grant: u64,
    pub(in crate::vfs_ro) change: Change,
}

impl AfterStep {
    fn run(mut self, op: u16, res: &Result<VfsMessage, i16>) {
        let change = core::mem::replace(&mut self.change, Change::None);
        if change == Change::None {
            return;
        }
        let mut saved = None;
        let mut guard = GRANTS.lock();
        let session = guard.iter_mut().find(|s| s.id == self.guest);
        if let Some(open) =
            session.and_then(|s| s.documents.iter_mut().find(|d| d.grant == self.grant))
        {
            match res {
                Ok(answer) if answer.status == STATUS_OK => {
                    open.rules
                        .done(change, op == OP_REPLACE && answer.arg0 == 1);
                    if op == OP_REPLACE {
                        saved = Some((open.programs.clone(), open.path()));
                    }
                }
                Ok(answer) if answer.status != STATUS_EEXIST => open.rules.refused(&change),
                // Nobody knows if the volume made the file. The rules keep its name for the cleaning.
                _ => {}
            }
            open.clean();
        }
        // The end of `self` takes this lock too.
        drop(guard);
        if let Some((programs, path)) = saved {
            crate::opened_files::saved(programs, &path, self.grant);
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

    /// Returns `true` when the same request of the guest must run once more: the guest got the file with
    /// this answer.
    pub fn asks_again(&self, res: &Result<VfsMessage, i16>) -> bool {
        matches!(&self.kind, StorageReplyKind::Remembered(file) if file.asks_again(self.guest, res))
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
        match core::mem::replace(&mut self.kind, StorageReplyKind::Raw) {
            StorageReplyKind::Remembered(file) => file.reply(self.guest, res),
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
