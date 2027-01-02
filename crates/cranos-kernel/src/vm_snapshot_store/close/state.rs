use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use cranos_runtime::kept_memory;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    close_work_is_known, write_close_mark_text_into, write_close_open_copies_msg_into,
};
use cranos_runtime::store_keys::Id;
use cranos_runtime::vm_snapshot::SnapshotStoreSlot;

use super::super::{STORE, wipe};
use crate::store_key;
use crate::sync::SpinMutex;

pub(super) type Work = Pin<Box<dyn Future<Output = Result<Looked, String>> + Send>>;

pub(super) struct Looked {
    pub(super) number: u64,
    pub(super) key: Id,
    pub(super) changes: u64,
    pub(super) open: Option<Vec<SnapshotStoreSlot>>,
    pub(super) damaged: Vec<SnapshotStoreSlot>,
}

pub(super) static WORK: SpinMutex<Option<(u64, Work)>> = SpinMutex::new(None);
pub(super) static LOOKED: SpinMutex<Option<Looked>> = SpinMutex::new(None);

pub(in super::super) fn stop() {
    drop(WORK.lock().take());
}

pub(in super::super) fn look_again() {
    stop();
    *LOOKED.lock() = None;
}

fn store_now() -> Option<(u64, u64)> {
    STORE
        .lock()
        .as_ref()
        .map(|store| (store.number, store.changes))
}

pub(super) fn due(key: Id) -> Option<u64> {
    let (number, changes) = store_now()?;
    let is_known = LOOKED.lock().as_ref().is_some_and(|looked| {
        close_work_is_known(
            looked.number,
            looked.key == key,
            looked.open.as_ref().is_some_and(Vec::is_empty),
            looked.changes,
            number,
            changes,
        )
    });
    (!is_known).then_some(number)
}

fn ask<T>(question: impl FnOnce(&Id, &[SnapshotStoreSlot]) -> T) -> Option<T> {
    let key = store_key::program_key()?;
    let (number, _) = store_now()?;
    let looked = LOOKED.lock();
    let looked = looked
        .as_ref()
        .filter(|looked| (looked.number, looked.key) == (number, key))?;
    Some(question(&key, looked.open.as_ref()?))
}

pub(in super::super) fn mark() -> Option<u64> {
    ask(|key, open| {
        let mut text = String::with_capacity(96 + open.len() * 16);
        write_close_mark_text_into(
            &mut text,
            key,
            open.iter().map(|slot| (slot.offset, slot.generation)),
        );
        kept_memory::mark(&text)
    })
}

/// The number of copies that a person with the disk can read, although the computer has a password. `None`: CranOS
/// does not know it yet.
pub fn open_copies() -> Option<usize> {
    ask(|_, open| open.len())
}

/// The state of this work for Settings, one word and a sentence. `None`: the computer has no password or no store.
pub fn progress() -> Option<(&'static str, String)> {
    let key = store_key::program_key()?;
    store_now()?;
    Some(match open_copies() {
        // The next change of the store starts it again.
        None if due(key).is_none() => (
            "Not finished",
            "CranOS cannot encrypt the memory that it saved before the password, because the disk gave an error. It \
             tries again when the next program closes, and after the next start of the computer."
                .into(),
        ),
        None => (
            "Working",
            "CranOS encrypts the memory that it saved before the password.".into(),
        ),
        Some(0) if wipe::has_failed() => (
            "Not finished",
            "The memory of all closed programs is encrypted. CranOS cannot overwrite the old places of this memory, \
             because the disk gave an error. It tries again after the next start of the computer."
                .into(),
        ),
        Some(0) if wipe::is_due() => (
            "Working",
            "CranOS overwrites the old places of this memory.".into(),
        ),
        Some(0) => (
            "Encrypted",
            "The memory of all closed programs is encrypted.".into(),
        ),
        Some(open) => {
            let mut msg = String::with_capacity(96);
            write_close_open_copies_msg_into(&mut msg, open);
            ("Not encrypted", msg)
        }
    })
}
