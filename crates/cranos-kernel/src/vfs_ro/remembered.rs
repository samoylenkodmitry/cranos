//! Files of earlier sessions. See [`crate::opened_files`].

use alloc::{boxed::Box, string::String, vec::Vec};

use cranos_runtime::document::grant_place;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::CompactVolName;
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    DynamicGrant, FLAG_IS_DIR, FLAG_WRITABLE, OP_STAT, STAT_MARK, STATUS_ENOENT, STATUS_OK,
    parse_host_path, sanitize_grant_display_name,
};

use crate::opened_files;
use crate::storage_bridge::{comes_back, service_vol_with};

use super::dispatch::DesktopDispatch;
use super::forward::{StorageReplyKind, StorageVfsForward, VfsReply};
use super::leases::GRANTS;

/// The guest gets this file only when it still has the mark.
pub(super) struct Remembered {
    /// The request of the guest.
    op: u16,
    grant: DynamicGrant,
    mark: Vec<u8>,
}

/// Answers the first look at a file that the person opened in an earlier session of this program, or the
/// first read of it. Only the desktop core calls this.
pub(super) fn prepare_remembered(guest: Binding, op: u16, path: &str) -> Option<DesktopDispatch> {
    let (number, name) = grant_place(path)?;
    let file = opened_files::find(guest, number)?;
    if name.is_empty() {
        if op != OP_STAT {
            return None;
        }
        return Some(DesktopDispatch::Reply(VfsReply {
            arg1: FLAG_IS_DIR,
            aux0: 0o040555,
            ..VfsReply::error(OP_STAT, STATUS_OK)
        }));
    }
    let vol = service_vol_with(&file.volume)?;
    if comes_back(&vol) {
        return Some(DesktopDispatch::Later { op });
    }
    let mut host_path = String::with_capacity(1 + vol.len() + file.path.len());
    host_path.push('/');
    host_path.push_str(&vol);
    host_path.push_str(&file.path);
    let display_name = sanitize_grant_display_name(&host_path, false);
    let target = parse_host_path(&host_path).ok()?;
    if name != display_name {
        return None;
    }
    let grant = DynamicGrant {
        id: number,
        display_name,
        target,
        is_dir: false,
        writable: false,
    };
    let remembered = Remembered {
        op,
        grant,
        mark: file.mark,
    };
    // The last part must be no link. A folder on the way was the choice of the person.
    Some(DesktopDispatch::StorageService(StorageVfsForward {
        vol: CompactVolName::from_str_inline(&vol),
        require_rw: false,
        op: OP_STAT,
        arg0: 0,
        arg1: STAT_MARK,
        aux0: 0,
        aux1: host_path.len() as u32,
        payload: host_path.into_bytes(),
        kind: StorageReplyKind::Remembered(Box::new(remembered)),
        after: None,
        touch: None,
    }))
}

impl Remembered {
    /// Gives the file to the guest, when it is still the same normal file. The person can press Forget
    /// before the answer of the volume, so this looks into the list again. Only the desktop core calls
    /// this, because [`prepare_remembered`] sent the request there.
    fn give_back(&self, guest: Binding, res: &Result<VfsMessage, i16>) -> Result<(), i16> {
        let answer = res.as_ref().map_err(|status| *status)?;
        let is_same = answer.status == STATUS_OK && answer.payload == self.mark;
        if !is_same || opened_files::find(guest, self.grant.id).is_none() {
            return Err(STATUS_ENOENT);
        }
        let mut guard = GRANTS.lock();
        let session = guard
            .iter_mut()
            .find(|s| s.id == guest)
            .ok_or(STATUS_ENOENT)?;
        if session.grants.iter().all(|g| g.id != self.grant.id) {
            session.add(self.grant.clone());
        }
        Ok(())
    }

    /// Returns `true` when the guest has the file now and its own request can run.
    pub(super) fn asks_again(&self, guest: Binding, res: &Result<VfsMessage, i16>) -> bool {
        self.op != OP_STAT && self.give_back(guest, res).is_ok()
    }

    pub(super) fn reply(&self, guest: Binding, res: Result<VfsMessage, i16>) -> VfsReply {
        if self.op != OP_STAT {
            return VfsReply::error(self.op, STATUS_ENOENT);
        }
        match self.give_back(guest, &res) {
            Err(status) => VfsReply::error(OP_STAT, status),
            Ok(()) => {
                let answer = VfsReply::from_raw(OP_STAT, res);
                VfsReply {
                    arg1: answer.arg1 & !FLAG_WRITABLE,
                    payload: Vec::new(),
                    ..answer
                }
            }
        }
    }
}
