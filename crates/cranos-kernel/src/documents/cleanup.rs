use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    StackBindingQueue, document_rpc_path_capacity,
};
use cranos_runtime::kernel_session_docs_hotpath::{
    format_document_old_bridge_toast_into, join_folder_child_bytes_into, scan_readdir_page_hidden,
};
use cranos_runtime::storage_rpc::RpcTicket;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{FLAG_IS_SYMLINK, OP_READDIR, OP_STAT, OP_UNLINK, STATUS_OK};

use super::access::OLD_BRIDGE;
use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{live_window, storage_bridge, vfs_ro};

struct Clean {
    vol: String,
    folder: String,
    work: Work,
}

enum Work {
    Remove(Vec<String>),
    Check {
        document: String,
        grant: (Binding, u64),
    },
    Search {
        document: String,
        cursor: u64,
        found: Vec<String>,
        seen: bool,
    },
}

const PAGE_BYTES: u32 = 32 << 10;
const MAX_CLEAN: usize = 64;

struct Queue {
    old: StackBindingQueue<16>,
    ended: bool,
    clean: VecDeque<Clean>,
    ticket: Option<RpcTicket>,
}

static QUEUE: SpinMutex<Queue> = SpinMutex::new(Queue {
    old: StackBindingQueue::new(),
    ended: false,
    clean: VecDeque::new(),
    ticket: None,
});
static BUSY: AtomicBool = AtomicBool::new(false);
static CLEAN_LEN: AtomicUsize = AtomicUsize::new(0);

/// The first message said that the program can change the file. This one corrects it.
pub fn tell_old_bridge(guest: Binding) {
    QUEUE.lock().old.push(guest);
    BUSY.store(true, Ordering::Release);
}

/// The list of the open files changed without an action of the person.
pub fn tell_end() {
    QUEUE.lock().ended = true;
    BUSY.store(true, Ordering::Release);
}

pub fn has_room() -> bool {
    CLEAN_LEN.load(Ordering::Acquire) < MAX_CLEAN
}

/// Deletes these hidden files of a document.
pub fn remove(vol: &str, folder: &str, names: Vec<String>) {
    if !names.is_empty() {
        push(Clean {
            vol: vol.into(),
            folder: folder.into(),
            work: Work::Remove(names),
        });
    }
}

/// Checks a document that a guest can change now, and deletes the hidden files that an earlier run
/// left beside it.
pub fn search(vol: &str, folder: &str, document: &str, grant: (Binding, u64)) {
    push(Clean {
        vol: vol.into(),
        folder: folder.into(),
        work: Work::Check {
            document: document.into(),
            grant,
        },
    });
}

fn push(clean: Clean) {
    let mut queue = QUEUE.lock();
    queue.clean.push_back(clean);
    CLEAN_LEN.store(queue.clean.len(), Ordering::Release);
    BUSY.store(true, Ordering::Release);
}

/// Does a small part of the work. The desktop loop calls this. Returns `true` when the desktop
/// changed.
pub fn poll(shared: &Shared) -> bool {
    if !BUSY.load(Ordering::Acquire) {
        return false;
    }
    poll_clean();
    let (old, ended) = {
        let mut queue = QUEUE.lock();
        BUSY.store(!queue.clean.is_empty(), Ordering::Release);
        (queue.old.take_all(), core::mem::take(&mut queue.ended))
    };
    if ended {
        shared.borrow_mut().notify();
    }
    for guest in old.iter() {
        let mut s = shared.borrow_mut();
        let label = live_window::trusted_label(guest, 0);
        let mut text = String::with_capacity(label.len() + OLD_BRIDGE.len() + 4);
        format_document_old_bridge_toast_into(&label, OLD_BRIDGE, &mut text);
        s.desktop.show_toast(text, now_nanos());
        s.notify();
    }
    ended || !old.is_empty()
}

fn poll_clean() {
    let (mut job, ticket) = {
        let mut queue = QUEUE.lock();
        let ticket = queue.ticket.take();
        let Some(job) = queue.clean.pop_front() else {
            return;
        };
        CLEAN_LEN.store(queue.clean.len(), Ordering::Release);
        (job, ticket)
    };
    let answer = match ticket.map(storage_bridge::poll_vfs2_rpc) {
        Some(None) => return keep(job, ticket),
        Some(answer) => answer,
        None => None,
    };
    let failed = matches!(answer, Some(Err(_)));
    if let (Work::Check { document, grant }, Some(Ok(file))) = (&mut job.work, &answer) {
        if file.status == STATUS_OK && file.arg1 & FLAG_IS_SYMLINK != 0 {
            vfs_ro::stop_changes(grant.0, grant.1);
        }
        let document = core::mem::take(document);
        job.work = Work::Search {
            document,
            cursor: 0,
            found: Vec::new(),
            seen: false,
        };
    } else if let (
        Work::Search {
            document,
            cursor,
            found,
            seen,
        },
        Some(Ok(page)),
    ) = (&mut job.work, &answer)
    {
        if page.status == STATUS_OK {
            let _ = scan_readdir_page_hidden(
                &page.payload,
                document,
                vfs_ro::uses_hidden,
                seen,
                |name| found.push(String::from(name)),
            );
        }
        *cursor = u64::from(page.arg1);
        if *cursor == 0 {
            // Without the document a hidden file could be the only copy.
            let names = if *seen {
                core::mem::take(found)
            } else {
                Vec::new()
            };
            job.work = Work::Remove(names);
        }
    }
    let base = job.folder.len() as u32;
    let next = match &mut job.work {
        Work::Remove(names) => names.pop().map(|name| {
            let mut bytes = Vec::with_capacity(document_rpc_path_capacity(&job.folder, &name));
            join_folder_child_bytes_into(&job.folder, &name, &mut bytes);
            (OP_UNLINK, 0, bytes, base)
        }),
        Work::Check { document, .. } => {
            let mut bytes = Vec::with_capacity(document_rpc_path_capacity(&job.folder, document));
            join_folder_child_bytes_into(&job.folder, document, &mut bytes);
            Some((OP_STAT, 0, bytes, base))
        }
        Work::Search { cursor, .. } => {
            Some((OP_READDIR, *cursor, job.folder.as_bytes().to_vec(), base))
        }
    };
    let sent = next
        .filter(|_| !failed)
        .and_then(|(op, arg0, bytes, base)| {
            storage_bridge::submit_vfs2_rpc(
                &job.vol,
                op == OP_UNLINK,
                op,
                arg0,
                PAGE_BYTES,
                0,
                base,
                bytes,
            )
            .ok()
        });
    if sent.is_some() {
        keep(job, sent);
    }
}

fn keep(job: Clean, ticket: Option<RpcTicket>) {
    let mut queue = QUEUE.lock();
    queue.clean.push_front(job);
    CLEAN_LEN.store(queue.clean.len(), Ordering::Release);
    queue.ticket = ticket;
}
