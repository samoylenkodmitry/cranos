use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::program_note::{self, ProgramNote};
use cranos_runtime::storage_vfs_hotpath::write_snapshot_store_status_json;
use cranos_runtime::vm_snapshot::SnapshotStoreIndex;

use super::backing::{NO_FILE, STORE, STORE_COMES, answered, ensure_store_open, has_answered};
use super::index_io::save_index;
use super::prefetch::{cancel_prefetch_for, clear_prefetch};
use super::{close, create, save, wipe};

/// Removes `app_key` for this boot at once. A job brings the change to the disk. Returns true after a change.
pub fn delete_slot(app_key: &str) -> bool {
    save::cancel(app_key);
    cancel_prefetch_for(|key| key == app_key);
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        save::remove_later(remove(app_key.into()));
        return false;
    };
    let removed = store.remove(app_key);
    save::remove_later(save_index(store.number));
    removed
}

/// Removes `app_key`. Returns true when no later boot can load it.
pub async fn forget(app_key: &str) -> bool {
    save::cancel(app_key);
    cancel_prefetch_for(|key| key == app_key);
    remove(app_key.into()).await
}

async fn remove(app_key: String) -> bool {
    answered().await;
    let number = {
        let mut guard = STORE.lock();
        let Some(store) = ensure_store_open(&mut guard) else {
            // A file that is only unusable now can still hold the copy.
            return NO_FILE.load(Ordering::Acquire);
        };
        store.remove(&app_key);
        store.number
    };
    save_index(number).await
}

/// Removes all programs like [`delete_slot`]. Returns their number.
pub fn clear_slots() -> usize {
    save::abandon();
    clear_prefetch();
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return 0;
    };
    let removed = store.index.slots.len();
    store.index.slots.clear();
    store
        .index
        .notes
        .iter_mut()
        .for_each(|note| note.prepared = false);
    store.changes += u64::from(removed > 0);
    save::remove_later(save_index(store.number));
    removed
}

fn ask<T>(question: impl FnOnce(&SnapshotStoreIndex) -> T) -> Option<T> {
    ensure_store_open(&mut STORE.lock()).map(|store| question(&store.index))
}

/// See [`SnapshotStoreIndex::is_prepared`].
pub fn is_prepared(app_key: &str) -> bool {
    ask(|index| index.is_prepared(app_key)).unwrap_or(false)
}

/// See [`SnapshotStoreIndex::has_version`].
pub fn has_version(app_key: &str, version: u64) -> bool {
    ask(|index| index.has_version(app_key, version)).unwrap_or(false)
}

/// See [`SnapshotStoreIndex::can_prepare`].
pub fn can_prepare(app_key: &str, version: u64) -> bool {
    ensure_store_open(&mut STORE.lock())
        .is_some_and(|store| store.index.can_prepare(store.capacity, app_key, version))
}

/// Borrows the current program notes slice under the store lock without cloning.
pub fn with_notes<R>(f: impl FnOnce(&[ProgramNote]) -> R) -> R {
    let mut guard = STORE.lock();
    match ensure_store_open(&mut guard) {
        Some(store) => f(&store.index.notes),
        None => f(&[]),
    }
}

/// What CranOS knows about the use of the programs.
pub fn notes() -> Vec<ProgramNote> {
    ask(|index| index.notes.clone()).unwrap_or_default()
}

/// Changes the notes and starts their way to the disk.
pub fn change_notes(change: impl FnOnce(&mut Vec<ProgramNote>)) {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return;
    };
    change(&mut store.index.notes);
    store.changes += 1;
    save::remove_later(save_index(store.number));
}

pub fn change_note(app_key: &str, change: impl FnOnce(&mut ProgramNote)) {
    change_notes(|notes| program_note::change(notes, app_key, change));
}

/// Returns whether `app_key` has a persisted slot in `vol0:/cranos/snapshots.img`.
pub fn has_slot(app_key: &str) -> bool {
    home_seq(app_key).is_some()
}

/// The disk has a copy of `app_key`, or the store does not know it yet.
pub fn may_have_slot(app_key: &str) -> bool {
    !has_answered() || STORE_COMES.load(Ordering::Acquire) || has_slot(app_key)
}

/// The memory that the persisted copy of `app_key` takes after its way back from the disk.
pub fn ram_bytes(app_key: &str) -> Option<u64> {
    if !wipe::allows(app_key) {
        return None;
    }
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(
        slots.iter().find(|s| s.app_key == app_key)?.chunk_count as u64
            * cranos_runtime::npt_plan::PAGE_2M,
    )
}

/// Returns what the persisted slot of `app_key` knows about its home.
pub fn home_seq(app_key: &str) -> Option<u64> {
    if !wipe::allows(app_key) {
        return None;
    }
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|s| s.app_key == app_key)?.home_write_seq)
}

/// JSON summary of persisted slots in `vol0:/cranos/snapshots.img` for `/vm/snapshots`.
pub fn status_json() -> String {
    let wipes = wipe::is_due();
    let open = close::open_copies();
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return create::unmounted_status_json();
    };
    let est = 256 + store.index.slots.len().saturating_mul(176);
    let mut out = String::with_capacity(est);
    write_snapshot_store_status_json(&mut out, store.capacity, &store.index, wipes, open);
    out
}
