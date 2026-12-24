//! The numbers of the copies in the store, for the list of the programs that come back.

use cranos_runtime::reopen::Store;

use super::{NEVER, NEXT_PROBE, NO_FILE, Ordering, STORE, create, ensure_store_open, save};

/// The number of the copy of a program in the index. Each new copy gets a higher one.
pub fn number(key: &str) -> Option<u64> {
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|slot| slot.app_key == key)?.generation)
}

/// The same number when the newest copy is on the disk.
pub fn saved_number(key: &str) -> Option<u64> {
    save::is_saved(key).then(|| number(key)).flatten()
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
