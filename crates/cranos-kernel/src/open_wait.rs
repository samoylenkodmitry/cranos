//! Files and links that wait until the desktop can read the image of their program.
//!
//! The App Installer can write an image to a volume that only the storage service reads. The service
//! starts with the first program, so an open can come before it. The open then waits here. The
//! desktop goes on in the meantime.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::intent::{IntentTarget, IntentVerb};
use cranos_runtime::linux_app::Entry;

use crate::cpu::now_nanos;
use crate::links::Question;
use crate::shell_ui::Shared;
use crate::storage_bridge;
use crate::svm_mmio::GuestDiskFile;
use crate::sync::SpinMutex;

/// The storage service starts in this time.
const LIMIT_NS: u64 = 25_000_000_000;

pub enum Open {
    File { path: String, verb: Option<IntentVerb>, target: IntentTarget },
    Link(Question),
}

impl Open {
    fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::File { path, target, .. }, Self::File { path: other, target: with, .. }) => {
                path == other && target == with
            }
            _ => false,
        }
    }
}

struct Waiting {
    open: Open,
    until_ns: u64,
}

static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());
static WAS_READY: AtomicBool = AtomicBool::new(false);

/// Returns `false` when the desktop cannot read the image of this program now.
pub fn can_read_image(entry: &Entry) -> bool {
    GuestDiskFile::look(&entry.disk()).is_ok()
}

/// Tells the person why a file or a link did not open. No old image has this text.
pub fn unread_image(entry: &Entry) -> String {
    let reason = if storage_bridge::is_service_ready() {
        "It is damaged or not there."
    } else {
        "The storage service did not start."
    };
    format!("CranOS cannot read the image of {}. {reason}", entry.label)
}

/// Starts the storage service and keeps the open until it runs. Returns a text for the person.
/// `what` is the file or the link. A service that runs has no such image, so there is no wait.
pub fn hold(entry: &Entry, open: Open, what: &str) -> Result<String, String> {
    if storage_bridge::is_service_ready() {
        return Err(unread_image(entry));
    }
    crate::tools::start_storage_service_vm()
        .map_err(|reason| format!("CranOS cannot read the image of {}. {reason}", entry.label))?;
    let mut waiting = WAITING.lock();
    // A person who opens the same file again while it waits wants it one time.
    waiting.retain(|w| !w.open.is_same(&open));
    waiting.push(Waiting { open, until_ns: now_nanos().saturating_add(LIMIT_NS) });
    Ok(format!("{what} opens in {} as soon as the storage service runs.", entry.label))
}

/// Opens what waited. The desktop loop calls this. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    let ready = storage_bridge::is_service_ready();
    if !WAS_READY.swap(ready, Ordering::Relaxed) && ready {
        // The pictures of some programs can be on a volume that only the service reads.
        crate::program_icons::retry();
    }
    if WAITING.lock().is_empty() {
        return false;
    }
    let now = now_nanos();
    let ended = ready || !crate::tools::is_storage_service_running();
    let ready: Vec<Waiting> = WAITING.lock().extract_if(.., |w| ended || now >= w.until_ns).collect();
    let changed = !ready.is_empty();
    for waiting in ready {
        match waiting.open {
            Open::File { path, verb, target } => {
                if let Err(reason) = crate::intents::open_after_wait(&path, verb, target, shared) {
                    let mut s = shared.borrow_mut();
                    s.files.status = reason.clone();
                    s.desktop.show_toast(format!("The file did not open: {reason}"), now);
                    s.notify();
                }
            }
            Open::Link(question) => crate::links::open_after_wait(shared, &question),
        }
    }
    changed
}
