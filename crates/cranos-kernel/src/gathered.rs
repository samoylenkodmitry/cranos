//! The guests that collect changes of files before they send them. The rules are in the runtime.
//!
//! The desktop core and the processors of guests use this list. Its holder waits for nothing else.

use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::gathered::Leases;
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;

static LEASES: SpinMutex<Leases> = SpinMutex::new(Leases::new());
/// Most requests need no look at the list.
static IN_USE: AtomicBool = AtomicBool::new(false);

/// Lets the only guest that can write in this folder collect its changes there for one second.
pub fn renew(guest: Binding, folder: &str) {
    let random = u32::from_le_bytes(crate::pal::random());
    LEASES.lock().renew(guest, folder, now_nanos(), random);
    IN_USE.store(true, Ordering::Release);
}

/// This number changes with each change of others in this folder.
pub fn others(guest: Binding, folder: &str) -> u32 {
    LEASES.lock().others(guest, folder)
}

/// Tells if this guest must wait for the changes of another guest.
pub fn is_taken(guest: Binding, path: &str) -> bool {
    IN_USE.load(Ordering::Acquire) && LEASES.lock().is_taken(guest, path, now_nanos())
}

/// The storage service gets this request of a guest or of the desktop.
pub fn sent(from: u16, op: u16, aux0: u32, payload: &[u8]) {
    if IN_USE.load(Ordering::Acquire) {
        LEASES.lock().sent(from, op, aux0, payload);
    }
}

/// The guest ended.
pub fn close(guest: Binding) {
    if IN_USE.load(Ordering::Acquire) {
        let mut leases = LEASES.lock();
        leases.close(guest);
        IN_USE.store(!leases.is_empty(), Ordering::Release);
    }
}
