use alloc::{string::String, vec::Vec};

use cranos_runtime::document::{Change, Step, grant_place};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{CompactVolName, vfs_pack_two_bases};
use cranos_runtime::kernel_pass3_vfs_npt_fs_hotpath::{
    pack_readdir_names_page_into, vfs_replace_payload_capacity,
};
use cranos_runtime::kernel_storage_nvme_zim_elf_hotpath::{
    write_vfs_doc_path_into, write_vfs_doc_replace_payload_into,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_DIR, FLAG_WRITABLE, OP_FALLOCATE, OP_FSYNC, OP_REPLACE, OP_TRUNCATE, OP_WRITE,
    REPLACE_KEEP_OLD, STATUS_EACCES, STATUS_ENOTDIR, STATUS_EXDEV, STATUS_OK, Vfs2Request,
};

use crate::storage_bridge::active_service_vol;
use crate::unsaved_files::Touch;

use super::dispatch::{VfsRpcDispatch, wait_or_refuse};
use super::forward::{
    AfterStep, DocTarget, StorageReplyKind, StorageVfsForward, VfsReply, one_doc_file_from_ref,
    one_path,
};
use super::leases::SessionLease;

const O_EXCL: u32 = 0o200;

// Answers a request for a document that the guest can change while `GRANTS` is already locked.
// Returns `None` for any other path.
pub(super) fn prepare_document_locked(
    session: &mut SessionLease,
    guest: Binding,
    req: &Vfs2Request,
    max_pay: usize,
) -> Option<VfsRpcDispatch> {
    if session.documents.is_empty() {
        return None;
    }
    let op = req.opcode();
    let refuse = |status| Some(VfsRpcDispatch::Immediate(VfsReply::error(op, status)));
    let first = grant_place(one_path(req));
    if first.is_none() && !matches!(req, Vfs2Request::Rename { .. }) {
        return None;
    }
    if let Vfs2Request::Stat {
        can_save: false, ..
    } = req
        && session
            .documents
            .iter()
            .any(|d| first.is_some_and(|(grant, _)| d.grant == grant))
    {
        session.old_bridge = true;
        for idx in (0..session.documents.len()).rev() {
            let grant = session.documents[idx].grant;
            session.stop_changes(grant);
        }
        crate::documents::tell_old_bridge(guest);
        return None;
    }
    let documents = &mut session.documents;
    let open_at = |place: Option<(u64, &str)>| {
        place.and_then(|(grant, _)| {
            documents
                .iter()
                .position(|d| d.grant == grant && !d.rules.is_stopped())
        })
    };
    let at = if let Vfs2Request::Rename { new_path, .. } = req {
        let second = grant_place(new_path);
        let (a, b) = (open_at(first), open_at(second));
        if a != b {
            return refuse(STATUS_EXDEV);
        }
        a?
    } else {
        open_at(first)?
    };
    let open = &mut documents[at];
    if let Some(answer) = wait_or_refuse(op, &open.vol, req.unsaved()) {
        return Some(answer);
    }
    let (grant, name) = first?;
    let reply = |arg1: u32, aux0: u32, payload: Vec<u8>| {
        Some(VfsRpcDispatch::Immediate(VfsReply {
            op,
            status: STATUS_OK,
            arg0: 0,
            arg1,
            aux0,
            aux1: 0,
            payload,
        }))
    };
    if let Vfs2Request::StatFs { .. } = req {
        return Some(VfsRpcDispatch::StorageService(one_doc_file_from_ref(
            DocTarget {
                vol: CompactVolName::from_str_inline(&open.vol),
                base: open.folder.len() as u32,
                folder: &open.folder,
                name: None,
                vol_rw: true,
                extra_create_flags: 0,
            },
            req,
            max_pay,
            None,
        )));
    }
    if name.is_empty() {
        return match req {
            Vfs2Request::Stat { .. } => reply(FLAG_IS_DIR | FLAG_WRITABLE, 0o040755, Vec::new()),
            Vfs2Request::ReadDir { cursor, .. } => {
                let names = open.rules.list();
                let mut packed = Vec::with_capacity(
                    max_pay.min(names.len().saturating_mul(40).saturating_add(16)),
                );
                let next = pack_readdir_names_page_into(names, *cursor, max_pay, &mut packed);
                reply(next, 0, packed)
            }
            // The folder has nothing of its own that needs a flush.
            Vfs2Request::Fsync { .. } => reply(0, 0, Vec::new()),
            _ => refuse(STATUS_EACCES),
        };
    }
    if let Vfs2Request::ReadDir { .. } = req {
        return refuse(STATUS_ENOTDIR);
    }
    let plan = match req {
        Vfs2Request::Rename {
            new_path, flags, ..
        } => {
            let to = grant_place(new_path).map_or("", |(_, name)| name);
            open.rules.plan_rename(name, to, *flags)
        }
        _ => open.rules.plan(name, req),
    };
    let plan = match plan {
        Ok(plan) => plan,
        Err(status) => {
            open.clean();
            return refuse(status);
        }
    };
    // The program can read a document that is a link, as before. A change follows no link.
    let document = open.rules.real();
    let vol = CompactVolName::from_str_inline(&open.vol);
    let vol_rw = matches!(req, Vfs2Request::Stat { .. })
        .then(|| active_service_vol(&open.vol).is_some_and(|(_, rw)| rw))
        .unwrap_or(true);
    let shown_path = || {
        let mut shown = String::with_capacity(open.folder.len() + 1 + document.len());
        write_vfs_doc_path_into(&open.folder, document, &mut shown);
        shown
    };
    let doc_base = |real: &str| {
        let path_len = open.folder.len() + 1 + real.len();
        let only_reads = !req.is_mutating() && real == document;
        if only_reads {
            path_len as u32
        } else {
            open.folder.len() as u32
        }
    };
    let doc_touch = match op {
        OP_WRITE | OP_TRUNCATE | OP_FALLOCATE => Some(Touch::Changed(shown_path())),
        OP_FSYNC => Some(Touch::Saved(shown_path())),
        _ => None,
    };
    let mut forward = match plan.step {
        Step::Nothing => return reply(0, 0, Vec::new()),
        Step::Same(ref real) | Step::Remove(ref real) => one_doc_file_from_ref(
            DocTarget {
                vol,
                base: doc_base(real),
                folder: &open.folder,
                name: Some(real),
                vol_rw,
                extra_create_flags: 0,
            },
            req,
            max_pay,
            doc_touch,
        ),
        Step::Create(ref hidden) => one_doc_file_from_ref(
            DocTarget {
                vol,
                base: doc_base(hidden),
                folder: &open.folder,
                name: Some(hidden),
                vol_rw,
                extra_create_flags: O_EXCL,
            },
            req,
            max_pay,
            doc_touch,
        ),
        Step::Replace {
            ref hidden,
            keep_old,
        } => {
            let keep = if keep_old { REPLACE_KEEP_OLD } else { 0 };
            let mut payload = Vec::with_capacity(vfs_replace_payload_capacity(
                open.folder.len(),
                hidden.len(),
                document.len(),
            ));
            let aux0 =
                write_vfs_doc_replace_payload_into(&open.folder, hidden, document, &mut payload);
            StorageVfsForward {
                vol,
                require_rw: true,
                op: OP_REPLACE,
                arg0: 0,
                arg1: keep,
                aux0,
                aux1: vfs_pack_two_bases(doc_base(hidden), doc_base(document)),
                payload,
                kind: StorageReplyKind::Changed,
                after: None,
                touch: Some(Touch::Saved(shown_path())),
            }
        }
    };
    if plan.change != Change::None || req.is_mutating() {
        open.rules.began();
        forward.after = Some(AfterStep {
            guest,
            grant,
            change: plan.change,
        });
    }
    Some(VfsRpcDispatch::StorageService(forward))
}
