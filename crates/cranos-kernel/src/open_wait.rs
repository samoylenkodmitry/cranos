//! Files and links that wait until the desktop can read the image of their program.
//!
//! The App Installer can write an image to a volume that only the storage service reads. The service
//! starts with the first program, so an open can come before it. The open then waits here. The
//! desktop goes on in the meantime.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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

struct Waiting {
    open: Open,
    until_ns: u64,
}

static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());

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

/// Starts the storage service and keeps the open until it runs.
pub fn hold(open: Open) -> Result<(), String> {
    crate::tools::start_storage_service_vm()?;
    WAITING.lock().push(Waiting { open, until_ns: now_nanos().saturating_add(LIMIT_NS) });
    Ok(())
}

/// Opens what waited. The desktop loop calls this. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    if WAITING.lock().is_empty() {
        return false;
    }
    let now = now_nanos();
    let ended = storage_bridge::is_service_ready() || !crate::tools::is_storage_service_running();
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
