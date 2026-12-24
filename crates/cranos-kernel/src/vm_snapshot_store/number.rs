//! The numbers of the copies in the store, for the list of the programs that come back.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::reopen::Store;

use super::{Expected, NEVER, NEXT_PROBE, NO_FILE, Ordering, STORE, create, ensure_store_open, save};
use crate::sync::SpinMutex;

/// The number of the copy of a program in the index. Each new copy gets a higher one.
pub fn number(key: &str) -> Option<u64> {
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|slot| slot.app_key == key)?.generation)
}

/// The copy of a program belongs to a guest with another image, memory size or number of processors.
/// The mark of the home is no part of this answer.
pub fn is_of_other_guest(key: &str, now: Expected) -> bool {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else { return false };
    let slot = store.index.slots.iter().find(|slot| slot.app_key == key);
    slot.is_some_and(|slot| Expected { home_write_seq: 0, ..now }.difference(slot).is_some())
}

/// The same number when the newest copy is on the disk.
pub fn saved_number(key: &str) -> Option<u64> {
    save::is_saved(key).then(|| number(key)).flatten()
}

/// The store was too small for these copies.
static NO_PLACE: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

pub(super) fn note_place(key: &str, found: bool) {
    let mut list = NO_PLACE.lock();
    list.retain(|other| other != key);
    if !found {
        list.push(key.into());
    }
}

pub fn found_no_place(key: &str) -> bool {
    NO_PLACE.lock().iter().any(|other| other == key)
}

/// Looks for the copy of a program.
pub fn look(key: &str) -> Store {
    if let Some(store) = ensure_store_open(&mut STORE.lock()) {
        let slot = store.index.slots.iter().find(|slot| slot.app_key == key);
        return Store::Open(slot.map(|slot| slot.generation));
    }
    // Without a store nobody looks for it again before a disk comes.
    if NEXT_PROBE.load(Ordering::Acquire) == NEVER { Store::Missing } else { Store::Opens }
}

/// A copy can go to the disk now, or after the start of a new store.
pub fn takes_copies() -> bool {
    super::is_open() || create::is_running() || lacks_file()
}

fn lacks_file() -> bool {
    NO_FILE.load(Ordering::Acquire) && create::unavailable_reason().is_none()
}

/// Nobody makes a new store during the last eject, so it begins with the end of the session.
pub fn prepare_for_copies() {
    if !super::is_open() && lacks_file() {
        let _ = create::start();
    }
}
