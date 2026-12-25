//! Copies that need the password of a person or a key that this computer does not have.
//!
//! The start of a copy tells the number of its key, see [`cranos_runtime::sealed::key_id`].
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::checkpoint;
use cranos_runtime::sealed;
use cranos_runtime::store_keys::{Found, Id};
use cranos_runtime::user_message::{KEY_UNREADABLE, MEMORY_LOCKED};
use cranos_runtime::vm_snapshot::SnapshotStoreSlot;

use super::{STORE, StoreBacking, answered, ensure_store_open, run, save, save_index, wipe};
use crate::cpu::now_nanos;
use crate::store_key::{self, State};

/// The keys come this long after the right password at most. A slow computer needs about a second.
const KEY_WAIT_NS: u64 = 15_000_000_000;

fn open_store<T>(number: u64, act: impl FnOnce(&mut StoreBacking) -> T) -> Option<T> {
    let mut guard = STORE.lock();
    ensure_store_open(&mut guard).filter(|store| store.number == number).map(act)
}

/// The number of the main key of a copy. `None`: the copy lies open, or the disk does not give its start.
async fn key_id(number: u64, slot: &SnapshotStoreSlot) -> Option<Id> {
    let job = open_store(number, |store| store.read(slot.offset, sealed::PREFIX))?.ok()?;
    sealed::key_id(&run(job).await.1.ok()?)
}

/// Finds the copies without a key before the first change of the store. The copies of a person stay, see
/// [`cranos_runtime::vm_snapshot::SnapshotStoreIndex::held`]. CranOS makes a prepared program again, so its copy
/// leaves.
pub(super) async fn look(number: u64) {
    // The answer needs all keys.
    if store_key::state() != State::Ready {
        return;
    }
    let programs = |store: &mut StoreBacking| {
        let slots = store.index.slots.iter().filter(|slot| !slot.app_key.starts_with("base:"));
        (!store.looked).then(|| slots.cloned().collect::<Vec<_>>())
    };
    let Some(slots) = open_store(number, programs).flatten() else { return };
    let mut without = Vec::new();
    for slot in slots {
        let Some(id) = key_id(number, &slot).await else { continue };
        let found = store_key::find(&id);
        if found != Found::Key(()) {
            without.push((slot, found));
        }
    }
    let removed = open_store(number, |store| {
        store.looked = true;
        let mut removed = false;
        for (slot, found) in &without {
            let key = &slot.app_key;
            if !store.index.slots.contains(slot) {
                continue;
            }
            if store.index.is_prepared(key) && *found == Found::Nothing {
                removed |= store.remove(key);
            } else {
                store.index.held.push(key.clone());
                crate::kprintln!("[vm-snapshot-store] '{key}' stays on the disk, but this computer has no key for it");
            }
        }
        removed
    });
    if removed == Some(true) {
        save::remove_later(save_index(number));
    }
}

/// Like [`look`] before CranOS chooses a program for a preparation.
pub async fn look_now() {
    let number = ensure_store_open(&mut STORE.lock()).map(|store| store.number);
    if let Some(number) = number {
        look(number).await;
    }
}

/// Waits for the key of the saved memory of a program that starts now. An error says that the key needs the
/// password of a person, or that the disk does not give it now. A start without it would lose the memory. A copy
/// whose key is gone is no error, and the program starts new.
pub async fn key_comes(app_key: &str) -> Result<(), String> {
    if !wipe::allows(app_key) {
        return Ok(());
    }
    answered().await;
    let copy = {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard);
        store.and_then(|store| Some((store.number, store.index.slots.iter().find(|slot| slot.app_key == app_key)?.clone())))
    };
    let Some((number, slot)) = copy else { return Ok(()) };
    let Some(id) = key_id(number, &slot).await else { return Ok(()) };
    let limit = now_nanos() + KEY_WAIT_NS;
    let mut tried = false;
    loop {
        match store_key::find(&id) {
            Found::Key(()) | Found::Nothing => return Ok(()),
            Found::Later if store_key::state() == State::Opening && now_nanos() < limit => checkpoint().await,
            Found::Later => return Err(MEMORY_LOCKED.into()),
            Found::Unreadable if tried => return Err(KEY_UNREADABLE.into()),
            Found::Unreadable => {
                store_key::read_again().await;
                tried = true;
            }
        }
    }
}
