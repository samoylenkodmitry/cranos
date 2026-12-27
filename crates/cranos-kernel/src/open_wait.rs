//! Files and links that wait until the desktop can read the image of their program.
//!
//! The App Installer can write an image to a volume that only the storage service reads. The service
//! starts with the first program, so an open can come before it. The open then waits here. The
//! desktop goes on in the meantime.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::intent::{IntentTarget, IntentVerb};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    OpenWaitReadyBuf, write_open_wait_failed_toast_into, write_open_wait_hold_msg_into,
};
use cranos_runtime::linux_app::Entry;

use crate::cpu::now_nanos;
use crate::links::Question;
use crate::shell_ui::Shared;
use crate::svm_mmio::GuestDiskFile;
use crate::sync::SpinMutex;
use crate::{live_window, storage_bridge};

const LIMIT_NS: u64 = 25_000_000_000;

pub enum Open {
    File {
        path: String,
        verb: Option<IntentVerb>,
        target: IntentTarget,
    },
    Link(Question),
}

impl Open {
    fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::File { path, target, .. },
                Self::File {
                    path: other,
                    target: with,
                    ..
                },
            ) => path == other && target == with,
            _ => false,
        }
    }
}

struct Waiting {
    open: Open,
    until_ns: u64,
}

static WAITING: SpinMutex<Vec<Waiting>> = SpinMutex::new(Vec::new());
static HAS_WAITING: AtomicBool = AtomicBool::new(false);
static WAS_READY: AtomicBool = AtomicBool::new(false);

/// What the desktop knows about the image of a program before an open.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Image {
    Readable,
    /// The storage service can have the image. The open has to wait for it.
    Later,
    /// A wait does not help. The start of the program tells the person why. The desktop does not know
    /// what the image can do, so the open must not use a way for older images.
    Unreadable,
}

/// `waited` means that the open waited once.
pub fn image(index: usize, entry: &Entry, waited: bool) -> Image {
    if live_window::is_in_use(index) || GuestDiskFile::look(&entry.disk()).is_ok() {
        Image::Readable
    } else if !waited
        && !storage_bridge::is_service_ready()
        && GuestDiskFile::needs_service(&entry.disk())
    {
        Image::Later
    } else {
        Image::Unreadable
    }
}

/// Starts the storage service and keeps the open until it runs. Returns a text for the person.
/// `what` is the file or the link.
pub fn hold(entry: &Entry, open: Open, what: &str) -> Result<String, String> {
    crate::tools::start_storage_service_vm()?;
    let mut waiting = WAITING.lock();
    // A person who opens the same file again while it waits wants it one time.
    waiting.retain(|w| !w.open.is_same(&open));
    waiting.push(Waiting {
        open,
        until_ns: now_nanos().saturating_add(LIMIT_NS),
    });
    HAS_WAITING.store(true, Ordering::Release);
    let mut msg = String::with_capacity(what.len() + entry.label.len() + 48);
    write_open_wait_hold_msg_into(what, &entry.label, &mut msg);
    Ok(msg)
}

/// Opens what waited. The desktop loop calls this. Returns `true` when the desktop changed.
pub fn poll(shared: &Shared) -> bool {
    let ready = storage_bridge::is_service_ready();
    if !WAS_READY.swap(ready, Ordering::Relaxed) && ready {
        // Some images can be on a volume that only the service reads.
        crate::disk_look::start();
        crate::program_icons::retry();
    }
    if !HAS_WAITING.load(Ordering::Acquire) {
        return false;
    }
    let now = now_nanos();
    // The look tells if a program takes links.
    let ended = if ready {
        !crate::disk_look::is_running()
    } else {
        !crate::tools::is_storage_service_running()
    };
    let mut ready_buf = OpenWaitReadyBuf::<Waiting, 8>::new();
    {
        let mut waiting = WAITING.lock();
        for item in waiting.extract_if(.., |w| ended || now >= w.until_ns) {
            ready_buf.push(item);
        }
        if waiting.is_empty() {
            HAS_WAITING.store(false, Ordering::Release);
        }
    }
    let changed = !ready_buf.is_empty();
    ready_buf.drain_into(|waiting| match waiting.open {
        Open::File { path, verb, target } => {
            if let Err(reason) = crate::intents::open_after_wait(&path, verb, target, shared) {
                let mut s = shared.borrow_mut();
                s.files.status.clear();
                s.files.status.push_str(&reason);
                let mut toast = String::with_capacity(reason.len() + 26);
                write_open_wait_failed_toast_into(&reason, &mut toast);
                s.desktop.show_toast(toast, now);
                s.notify();
            }
        }
        Open::Link(question) => crate::links::open_after_wait(shared, &question),
    });
    changed
}
