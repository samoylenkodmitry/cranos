//! Copies that need the password of a person or a key that this computer does not have.
//!
//! The start of a copy tells the number of its key, see [`cranos_runtime::sealed::key_id`].
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::sealed;
use cranos_runtime::store_keys::{Found, Id};
use cranos_runtime::user_message::{KEY_UNREADABLE, MEMORY_LOCKED, MEMORY_NO_KEY};
use cranos_runtime::vm_snapshot::SnapshotStoreSlot;

use super::{STORE, StoreBacking, answered, close, ensure_store_open, run, save, save_index, wipe};
use crate::cpu::now_nanos;
use crate::store_key::{self, State};
use crate::sync::SpinMutex;

// The keys come this long after the right password at most. A slow computer needs about a second.
const KEY_WAIT_NS: u64 = 15_000_000_000;

type Work = Pin<Box<dyn Future<Output = ()> + Send>>;

static LOOK: SpinMutex<Option<Work>> = SpinMutex::new(None);

fn open_store<T>(number: u64, act: impl FnOnce(&mut StoreBacking) -> T) -> Option<T> {
    let mut guard = STORE.lock();
    ensure_store_open(&mut guard)
        .filter(|store| store.number == number)
        .map(act)
}

// The number of the main key of a copy. `Ok(None)`: the copy lies open. An error says that the disk does not give its
// start.
async fn key_id(number: u64, slot: &SnapshotStoreSlot) -> Result<Option<Id>, ()> {
    // After a fault one more read shows if the disk has it. The start of a program does the same.
    for _ in 0..2 {
        let job = open_store(number, |store| store.read(slot.offset, sealed::PREFIX))
            .and_then(Result::ok)
            .ok_or(())?;
        if let Ok(head) = run(job).await.1 {
            return Ok(sealed::key_id(&head));
        }
    }
    Err(())
}

// Finds the copies without a key before the first change of the store. The copies of a person stay, see
// [`cranos_runtime::vm_snapshot::SnapshotStoreIndex::held`]. CranOS makes a prepared program again, so its copy
// leaves.
pub(super) async fn look(number: u64) {
    // The answer needs all keys.
    if store_key::state() != State::Ready {
        return;
    }
    let programs = |store: &mut StoreBacking| {
        if store.looked {
            return None;
        }
        let mut out = Vec::with_capacity(store.index.slots.len());
        for slot in &store.index.slots {
            if !slot.app_key.starts_with("base:") {
                out.push(slot.clone());
            }
        }
        Some(out)
    };
    let Some(slots) = open_store(number, programs).flatten() else {
        return;
    };
    let (mut copies, mut has_unread) = (Vec::with_capacity(slots.len()), false);
    for slot in slots {
        match key_id(number, &slot).await {
            Ok(Some(id)) => copies.push((slot, id)),
            Ok(None) => {}
            Err(()) => has_unread = true,
        }
    }
    // A key can come during the reads. Nothing waits from here on.
    let mut without = Vec::with_capacity(copies.len());
    for (slot, id) in copies {
        let found = store_key::find(&id);
        if found != Found::Key(()) {
            without.push((slot, id, found));
        }
    }
    let removed = open_store(number, |store| {
        if core::mem::replace(&mut store.looked, true) {
            return false;
        }
        store.has_unread = has_unread;
        let mut removed = false;
        for (slot, id, found) in without {
            if !store.index.slots.contains(&slot) {
                continue;
            }
            if store.index.is_prepared(&slot.app_key) && found == Found::Nothing {
                removed |= store.remove(&slot.app_key);
            } else {
                crate::kprintln!(
                    "[vm-snapshot-store] '{}' stays on the disk, but this computer has no key for it",
                    slot.app_key
                );
                if found == Found::Nothing {
                    store.index.held.push(slot.app_key.clone());
                    store.without_key.push((slot, id));
                } else {
                    store.index.held.push(slot.app_key);
                }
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

// Does a part of [`look`]. Returns false when CranOS knows all copies.
pub(super) fn step() -> bool {
    let work = LOOK.lock().take();
    let begin = || -> Option<Work> {
        let is_ready = store_key::state() == State::Ready;
        let number = STORE
            .lock()
            .as_ref()
            .filter(|store| is_ready && !store.looked)?
            .number;
        Some(Box::pin(look(number)))
    };
    let Some(mut work) = work.or_else(begin) else {
        return false;
    };
    if work
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_pending()
    {
        *LOOK.lock() = Some(work);
    }
    true
}

/// A key came for copies without one.
pub fn look_again() {
    *LOOK.lock() = None;
    if let Some(store) = STORE.lock().as_mut() {
        store.looked = false;
        store.index.held.clear();
        store.without_key.clear();
    }
    close::look_again();
}

/// The names of the copies whose key this computer does not have. The second value says that a password from before
/// opens the copy. `None`: CranOS does not know the copies yet.
pub fn without_key() -> Option<Vec<(String, bool)>> {
    let store = STORE.lock();
    let store = store.as_ref().filter(|store| store.looked)?;
    let mut out = Vec::with_capacity(store.without_key.len());
    for (slot, id) in &store.without_key {
        if store.index.slots.contains(slot) {
            out.push((slot.app_key.clone(), store_key::is_behind_old(id)));
        }
    }
    Some(out)
}

/// The numbers of the keys that a copy still needs. `None`: CranOS does not know them, or the disk did not give the
/// start of each copy.
pub fn needed_keys() -> Option<Vec<Id>> {
    let store = STORE.lock();
    let store = store
        .as_ref()
        .filter(|store| store.looked && !store.has_unread)?;
    let mut out = Vec::with_capacity(store.without_key.len());
    for (slot, id) in &store.without_key {
        if store.index.slots.contains(slot) {
            out.push(*id);
        }
    }
    Some(out)
}

/// Waits for the key of the saved memory of a program that starts now. An error says that the key needs the
/// password of a person, that this computer does not have it, or that the disk does not give it now. A start
/// without it would lose the memory.
pub async fn key_comes(app_key: &str) -> Result<(), String> {
    if !wipe::allows(app_key) {
        return Ok(());
    }
    answered().await;
    let copy = {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard);
        store.and_then(|store| {
            Some((
                store.number,
                store
                    .index
                    .slots
                    .iter()
                    .find(|slot| slot.app_key == app_key)?
                    .clone(),
            ))
        })
    };
    let Some((number, slot)) = copy else {
        return Ok(());
    };
    let Ok(Some(id)) = key_id(number, &slot).await else {
        return Ok(());
    };
    let limit = now_nanos() + KEY_WAIT_NS;
    let mut tried = false;
    loop {
        match store_key::find(&id) {
            Found::Key(()) => return Ok(()),
            Found::Nothing if super::is_prepared(app_key) => return Ok(()),
            Found::Nothing => return Err(MEMORY_NO_KEY.into()),
            Found::Later if store_key::state() == State::Opening && now_nanos() < limit => {
                checkpoint().await
            }
            Found::Later => return Err(MEMORY_LOCKED.into()),
            Found::Unreadable if tried => return Err(KEY_UNREADABLE.into()),
            Found::Unreadable => {
                store_key::read_again().await;
                tried = true;
            }
        }
    }
}
