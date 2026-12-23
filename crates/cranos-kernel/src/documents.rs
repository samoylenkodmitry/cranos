//! Documents that programs in guests can change. Open gives a program this right for one file and
//! one session. The rules for the names are in `cranos_runtime::document`.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::document::hidden_start;
use cranos_runtime::intent::{IntentTarget, IntentVerb};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::storage_rpc::RpcTicket;
use cranos_runtime::vfs_bridge::{
    HostVfsTarget, OP_READDIR, OP_UNLINK, STATUS_OK, unpack_readdir_page,
};

use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{live_window, storage_bridge, vfs_ro};

/// An image with this file has a file bridge that can write.
const WRITE_MARKER: &str = "cran-document-write-v1";
/// The storage service starts in this time. After it the document opens only for reading.
const SERVICE_WAIT_NS: u64 = 25_000_000_000;

/// How a program gets a file.
pub enum Access {
    Change,
    /// The text tells the person why the program cannot change the file.
    Read(&'static str),
    /// The storage service starts first.
    Wait,
}

/// Decides if a program can change this file. Another guest with the same file comes later, in
/// `vfs_ro`, because the answer can change until the program starts.
pub fn access(entry: &Entry, target: &HostVfsTarget, waited: bool) -> Access {
    let Some((vol, _)) = target.service_path() else {
        return Access::Read("This place is read-only for programs.");
    };
    if !crate::ext4::container_image_has_root_file(&entry.disk(), WRITE_MARKER) {
        return Access::Read("The image of this program is older. Install the program again to change files.");
    }
    if !storage_bridge::is_service_ready() && !waited {
        // An old home needs its volume for itself. The service would take the volume from it.
        if live_window::catalog().iter().any(|e| e.home.is_some()) {
            return Access::Read("A program here has a home of an older version. It needs the volume for itself.");
        }
        return Access::Wait;
    }
    match storage_bridge::active_service_vol(&vol) {
        Some((_, true)) if storage_bridge::can_replace() => Access::Change,
        Some((_, true)) => Access::Read("The file STORAGE.CPO is older than the desktop."),
        _ => Access::Read("The volume is read-only."),
    }
}

/// An open request that waits for the storage service.
struct Waiting {
    path: String,
    verb: Option<IntentVerb>,
    target: IntentTarget,
    until_ns: u64,
}

/// Hidden files that no program needs any more.
struct Clean {
    vol: String,
    /// The path of the folder in the service.
    folder: String,
    work: Work,
}

enum Work {
    Remove(Vec<String>),
    /// Look for files that a power loss left beside this document.
    Search { document: String, cursor: u64, found: Vec<String>, seen: bool },
}

struct Queue {
    waiting: Vec<Waiting>,
    clean: VecDeque<Clean>,
    ticket: Option<RpcTicket>,
}

static QUEUE: SpinMutex<Queue> =
    SpinMutex::new(Queue { waiting: Vec::new(), clean: VecDeque::new(), ticket: None });
static BUSY: AtomicBool = AtomicBool::new(false);

/// Opens the file when the storage service runs.
pub fn open_later(path: &str, verb: Option<IntentVerb>, target: IntentTarget) -> Result<(), String> {
    crate::tools::start_storage_service_vm()?;
    let until_ns = now_nanos().saturating_add(SERVICE_WAIT_NS);
    QUEUE.lock().waiting.push(Waiting { path: path.into(), verb, target, until_ns });
    BUSY.store(true, Ordering::Release);
    Ok(())
}

/// Deletes these hidden files of a document.
pub fn remove(vol: String, folder: String, names: Vec<String>) {
    if !names.is_empty() {
        push(Clean { vol, folder, work: Work::Remove(names) });
    }
}

/// Deletes the hidden files that an earlier run left beside this document.
pub fn search(vol: String, folder: String, document: String) {
    push(Clean { vol, folder, work: Work::Search { document, cursor: 0, found: Vec::new(), seen: false } });
}

fn push(clean: Clean) {
    QUEUE.lock().clean.push_back(clean);
    BUSY.store(true, Ordering::Release);
}

/// Does a small part of the work. The desktop loop calls this. Returns `true` when the desktop
/// changed.
pub fn poll(shared: &Shared) -> bool {
    if !BUSY.load(Ordering::Acquire) {
        return false;
    }
    let ready = storage_bridge::is_service_ready();
    let now = now_nanos();
    poll_clean();
    let opened: Vec<Waiting> = {
        let mut queue = QUEUE.lock();
        let opened = queue.waiting.extract_if(.., |w| ready || now >= w.until_ns).collect();
        BUSY.store(!queue.waiting.is_empty() || !queue.clean.is_empty(), Ordering::Release);
        opened
    };
    let changed = !opened.is_empty();
    for w in opened {
        if let Err(reason) = crate::intents::dispatch_after_wait(&w.path, w.verb, w.target, shared) {
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(reason, now);
            s.notify();
        }
    }
    changed
}

/// Sends one request at a time. A volume that went away ends its work.
fn poll_clean() {
    let (mut job, ticket) = {
        let mut queue = QUEUE.lock();
        let ticket = queue.ticket.take();
        let Some(job) = queue.clean.pop_front() else { return };
        (job, ticket)
    };
    let answer = match ticket.map(storage_bridge::poll_vfs2_rpc) {
        Some(None) => return keep(job, ticket),
        Some(answer) => answer,
        None => None,
    };
    let failed = matches!(answer, Some(Err(_)));
    if let (Work::Search { document, cursor, found, seen }, Some(Ok(page))) = (&mut job.work, &answer) {
        let entries = if page.status == STATUS_OK { unpack_readdir_page(&page.payload).ok() } else { None };
        let start = hidden_start(document);
        for entry in entries.into_iter().flatten().filter(|e| !e.is_dir) {
            *seen |= entry.name == *document;
            if entry.name.starts_with(&start) && !vfs_ro::uses_hidden(&entry.name) {
                found.push(entry.name);
            }
        }
        *cursor = u64::from(page.arg1);
        if *cursor == 0 {
            // Without the document a hidden file could be the only copy.
            let names = if *seen { core::mem::take(found) } else { Vec::new() };
            job.work = Work::Remove(names);
        }
    }
    let base = job.folder.len() as u32;
    let next = match &mut job.work {
        Work::Remove(names) => names.pop().map(|name| (OP_UNLINK, 0, format!("{}/{name}", job.folder), base)),
        Work::Search { cursor, .. } => Some((OP_READDIR, *cursor, job.folder.clone(), base)),
    };
    let sent = next.filter(|_| !failed).and_then(|(op, arg0, path, base)| {
        let bytes = path.into_bytes();
        storage_bridge::submit_vfs2_rpc(&job.vol, op == OP_UNLINK, op, arg0, 0, 0, base, bytes).ok()
    });
    if sent.is_some() {
        keep(job, sent);
    }
}

fn keep(job: Clean, ticket: Option<RpcTicket>) {
    let mut queue = QUEUE.lock();
    queue.clean.push_front(job);
    queue.ticket = ticket;
}

/// Splits a file on a volume into the volume, the folder in the service and the name.
pub fn place(target: &HostVfsTarget) -> Option<(String, String, String)> {
    let (vol, path) = target.service_path()?;
    let (folder, name) = path.rsplit_once('/')?;
    (!name.is_empty()).then(|| (vol.clone(), format!("/{vol}{folder}"), String::from(name)))
}
