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
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    FLAG_IS_SYMLINK, HostVfsTarget, OP_READDIR, OP_STAT, OP_UNLINK, STATUS_OK, unpack_readdir_page,
};

use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{live_window, storage_bridge, vfs_ro};

/// An image with this file has a file bridge that can write.
const WRITE_MARKER: &str = "cran-document-write-v1";
const OLD_BRIDGE: &str = "The program still runs with older CranOS tools. Quit it and open the file again.";
/// The storage service starts in this time. After it the document opens only for reading.
const SERVICE_WAIT_NS: u64 = 25_000_000_000;

/// How a program gets a file.
pub enum Access {
    Change,
    /// The text tells the person why the program cannot change the file. It can be empty.
    Read(String),
    /// The storage service starts first.
    Wait,
}

/// The image has a bridge that saves documents, or this kernel brings one. A guest from kept memory
/// can still have an older bridge. `vfs_ro` sees that at the first request.
fn bridge_can_save(entry: &Entry) -> bool {
    let disk = entry.disk();
    crate::ext4::container_image_has_root_file(&disk, WRITE_MARKER)
        || !crate::svm::GUEST_TOOLS.is_empty() && crate::ext4::container_image_has_vfs_ro(&disk)
}

/// Decides if a program can change this file. `vfs_ro` looks again for another guest with the same
/// file, because the answer can change until the program starts.
pub fn access(entry: &Entry, target: &HostVfsTarget, guest: Option<Binding>, waited: bool) -> Access {
    let read = |why: &str| Access::Read(why.into());
    let Some((vol, _)) = target.service_path() else {
        return read("This place is read-only for programs.");
    };
    if guest.is_some_and(vfs_ro::has_old_bridge) {
        return read(OLD_BRIDGE);
    }
    if !bridge_can_save(entry) {
        return read("The image of this program is older. Install the program again to change files.");
    }
    if !storage_bridge::is_service_ready() && !waited {
        // An old home needs its volume for itself. The service would take the volume from it.
        if live_window::catalog().iter().any(|e| e.home.is_some()) {
            return read("A program here has a home of an older version. It needs the volume for itself.");
        }
        return Access::Wait;
    }
    match storage_bridge::active_service_vol(&vol) {
        Some((_, true)) if !storage_bridge::can_replace() => read("The file STORAGE.CPO is older than the desktop."),
        Some((_, true)) => taken(target, guest).map_or(Access::Change, Access::Read),
        _ => read("The volume is read-only."),
    }
}

/// Tells the person what the program can do with the file.
pub fn status(path: &str, program: &str, access: &Access) -> String {
    let name = path.rsplit(['/', ':']).next().unwrap_or(path);
    match access {
        Access::Read(why) => {
            let text = format!("{program} opened {name}. The file is read-only there. {why}");
            text.trim_end().into()
        }
        _ => format!("{program} opened {name}. It can change this file until its session ends."),
    }
}

/// The first program with a file can change it. Another one can only read it until then.
/// `guest` is the guest that opens the file, when it runs.
fn taken(target: &HostVfsTarget, guest: Option<Binding>) -> Option<String> {
    let writer = vfs_ro::writer_of(target).filter(|writer| Some(*writer) != guest)?;
    Some(format!("{} can change it now.", live_window::trusted_label(writer, 0)))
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
    /// Look if the document is a link. The guest with this grant cannot change a link.
    Check { document: String, grant: (Binding, u64) },
    /// Look for files that a power loss left beside this document.
    Search { document: String, cursor: u64, found: Vec<String>, seen: bool },
}

/// The names of a folder come in parts of this size.
const PAGE_BYTES: u32 = 32 << 10;
/// Files that wait for a delete at one time. Documents keep more of them in their own lists.
const MAX_CLEAN: usize = 64;

struct Queue {
    /// Guests with an older bridge. The person already read that the program can change the file.
    old: Vec<Binding>,
    waiting: Vec<Waiting>,
    clean: VecDeque<Clean>,
    ticket: Option<RpcTicket>,
}

static QUEUE: SpinMutex<Queue> =
    SpinMutex::new(Queue { old: Vec::new(), waiting: Vec::new(), clean: VecDeque::new(), ticket: None });
static BUSY: AtomicBool = AtomicBool::new(false);

/// Opens the file when the storage service runs.
pub fn open_later(path: &str, verb: Option<IntentVerb>, target: IntentTarget) -> Result<(), String> {
    crate::tools::start_storage_service_vm()?;
    let until_ns = now_nanos().saturating_add(SERVICE_WAIT_NS);
    QUEUE.lock().waiting.push(Waiting { path: path.into(), verb, target, until_ns });
    BUSY.store(true, Ordering::Release);
    Ok(())
}

/// The first message said that the program can change the file. This one corrects it.
pub fn tell_old_bridge(guest: Binding) {
    QUEUE.lock().old.push(guest);
    BUSY.store(true, Ordering::Release);
}

pub fn has_room() -> bool {
    QUEUE.lock().clean.len() < MAX_CLEAN
}

/// Deletes these hidden files of a document.
pub fn remove(vol: &str, folder: &str, names: Vec<String>) {
    if !names.is_empty() {
        push(Clean { vol: vol.into(), folder: folder.into(), work: Work::Remove(names) });
    }
}

/// Checks a document that a guest can change now, and deletes the hidden files that an earlier run
/// left beside it.
pub fn search(vol: &str, folder: &str, document: &str, grant: (Binding, u64)) {
    push(Clean { vol: vol.into(), folder: folder.into(), work: Work::Check { document: document.into(), grant } });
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
    let (old, opened): (Vec<Binding>, Vec<Waiting>) = {
        let mut queue = QUEUE.lock();
        let old = core::mem::take(&mut queue.old);
        let opened = queue.waiting.extract_if(.., |w| ready || now >= w.until_ns).collect();
        BUSY.store(!queue.waiting.is_empty() || !queue.clean.is_empty(), Ordering::Release);
        (old, opened)
    };
    let changed = !opened.is_empty() || !old.is_empty();
    for guest in old {
        let mut s = shared.borrow_mut();
        let text = format!("{} can only read the file. {OLD_BRIDGE}", live_window::trusted_label(guest, 0));
        s.desktop.show_toast(text, now);
        s.notify();
    }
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
    if let (Work::Check { document, grant }, Some(Ok(file))) = (&mut job.work, &answer) {
        if file.status == STATUS_OK && file.arg1 & FLAG_IS_SYMLINK != 0 {
            vfs_ro::stop_changes(grant.0, grant.1);
        }
        let document = core::mem::take(document);
        job.work = Work::Search { document, cursor: 0, found: Vec::new(), seen: false };
    } else if let (Work::Search { document, cursor, found, seen }, Some(Ok(page))) = (&mut job.work, &answer) {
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
        Work::Check { document, .. } => Some((OP_STAT, 0, format!("{}/{document}", job.folder), base)),
        Work::Search { cursor, .. } => Some((OP_READDIR, *cursor, job.folder.clone(), base)),
    };
    let sent = next.filter(|_| !failed).and_then(|(op, arg0, path, base)| {
        let bytes = path.into_bytes();
        storage_bridge::submit_vfs2_rpc(&job.vol, op == OP_UNLINK, op, arg0, PAGE_BYTES, 0, base, bytes).ok()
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
