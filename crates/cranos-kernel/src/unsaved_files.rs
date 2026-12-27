//! Tells the person which program lost changes when the storage service ended without an unmount. The
//! rules are in the runtime.

use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_unsaved_loss_body_into, write_unsaved_loss_title_into,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::{Time, UnsavedFiles, time};

use crate::cpu::now_nanos;
use crate::shell_ui::Shared;
use crate::sync::SpinMutex;
use crate::{disk_space, storage_bridge};

/// The last answer of the service can tell that it unmounted the disks.
const LOOK_AFTER_NS: u64 = 1_000_000_000;

static FILES: SpinMutex<UnsavedFiles> = SpinMutex::new(UnsavedFiles::new());
/// A program without a name is in the list.
static NAMELESS: AtomicBool = AtomicBool::new(false);
static LOOK_NS: AtomicU64 = AtomicU64::new(0);
static STAY_CLOSED: AtomicBool = AtomicBool::new(false);

/// A request of a program on a volume that matters for the list.
#[derive(Clone)]
pub enum Touch {
    Changed(String),
    Moved { from: String, to: String },
    Removed(String),
    /// A save to the drive. It counts after its answer.
    Saved(String),
}

/// The storage service has this request now. Every core can call it.
pub fn sent(guest: Binding, vol: &str, touch: &Touch) {
    let now = time(now_nanos());
    let mut files = FILES.lock();
    match touch {
        Touch::Changed(path) => files.changed(guest, vol, path, now),
        Touch::Moved { from, to } => files.moved(guest, vol, from, to, now, storage_bridge::names_after(vol)),
        Touch::Removed(path) => return files.removed(guest, vol, path),
        Touch::Saved(_) => return,
    }
    NAMELESS.store(true, Ordering::Release);
}

/// The disk has the changes of this file from before `began`.
pub fn saved(guest: Binding, vol: &str, path: &str, began: Time) {
    FILES.lock().saved(guest, vol, path, began);
}

/// The disk has all changes of the volume from before this time.
pub fn volume_saved(vol: &str, began_ns: u64) {
    FILES.lock().volume_saved(vol, time(began_ns));
}

/// A disk with open changes lost its service.
pub fn look_for_losses() {
    LOOK_NS.store(now_nanos() + LOOK_AFTER_NS, Ordering::Release);
}

/// The service ended too often, so it does not start again by itself.
pub fn disks_stay_closed() {
    STAY_CLOSED.store(true, Ordering::Release);
}

/// Returns `true` when the desktop has a new message.
pub fn poll(shared: &Shared) -> bool {
    if NAMELESS.swap(false, Ordering::AcqRel) {
        let guests = FILES.lock().nameless();
        for guest in guests {
            let name = disk_space::name_of(guest);
            FILES.lock().name(guest, &name);
        }
    }
    let mut changed = false;
    let look = LOOK_NS.load(Ordering::Acquire);
    if look != 0 && now_nanos() >= look {
        LOOK_NS.store(0, Ordering::Release);
        let losses = FILES.lock().take_lost(storage_bridge::last_crash);
        for loss in losses {
            let name = loss.program.unwrap_or_else(|| disk_space::name_of(loss.guest));
            let file = loss.path.rsplit('/').next().unwrap_or_default();
            let mut title = String::with_capacity(name.len() + 15);
            write_unsaved_loss_title_into(&mut title, &name);
            let text = |_: &str| {
                let mut body = String::with_capacity(84 + file.len());
                write_unsaved_loss_body_into(&mut body, file, loss.more_files);
                body
            };
            disk_space::tell(shared, &loss.vol, title, text);
            changed = true;
        }
    }
    if STAY_CLOSED.swap(false, Ordering::AcqRel) {
        let text = |_: &str| String::from("Programs cannot use their files. Restart the computer.");
        disk_space::tell(shared, "vol0", "CranOS cannot open the disks".into(), text);
        changed = true;
    }
    changed
}
