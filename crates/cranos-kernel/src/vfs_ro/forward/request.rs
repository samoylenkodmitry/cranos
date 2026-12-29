use alloc::vec::Vec;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::CompactVolName;
use cranos_runtime::storage_rpc::{RpcTicket, STATUS_NOT_SENT, VfsMessage};
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::time;
use cranos_runtime::vfs_bridge::{OP_FSYNC, STATUS_EIO};

use crate::storage_bridge::comes_back;
use crate::unsaved_files::Touch;

use super::pending::{AfterStep, PendingStorageReply};
use super::reply::{StorageReplyKind, VfsReply};

/// Validated `VFS2` request ready to submit to `storage-service` either synchronously or via the
/// non-blocking pooled broker.
pub struct StorageVfsForward {
    pub(in crate::vfs_ro) vol: CompactVolName,
    pub(in crate::vfs_ro) require_rw: bool,
    pub(in crate::vfs_ro) op: u16,
    pub(in crate::vfs_ro) arg0: u64,
    pub(in crate::vfs_ro) arg1: u32,
    pub(in crate::vfs_ro) aux0: u32,
    pub(in crate::vfs_ro) aux1: u32,
    pub(in crate::vfs_ro) payload: Vec<u8>,
    pub(in crate::vfs_ro) kind: StorageReplyKind,
    pub(in crate::vfs_ro) after: Option<AfterStep>,
    pub(in crate::vfs_ro) touch: Option<Touch>,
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
