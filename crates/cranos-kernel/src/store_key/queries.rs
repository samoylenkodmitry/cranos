use cranos_runtime::checkpoint;
use cranos_runtime::sealed::{Save, Sealed};
use cranos_runtime::store_keys::{Closed, Found, Id, Kind, Older, State};

use crate::pal;

use super::state::KEYS;

pub fn state() -> State {
    KEYS.lock().state()
}

/// CranOS has all keys that it can get now.
pub fn is_settled() -> bool {
    let keys = KEYS.lock();
    keys.state() == State::Ready && !keys.comes_soon()
}

/// CranOS can make a new copy of this kind now.
pub fn can_save(kind: Kind) -> bool {
    is_settled() && KEYS.lock().for_save(kind).is_ok()
}

/// The number of the main key for the programs. `None`: the computer has no password, or its key is not there.
pub fn program_key() -> Option<Id> {
    if !is_settled() {
        return None;
    }
    KEYS.lock()
        .for_save(Kind::Programs)
        .ok()
        .flatten()
        .map(|main| main.id)
}

/// A new key for one save. `None`: the copy lies open, because the computer has no password.
pub async fn new_save(kind: Kind) -> Result<Option<Save>, &'static str> {
    while KEYS.lock().comes_soon() {
        checkpoint().await;
    }
    KEYS.lock()
        .for_save(kind)?
        .map(|main| Save::new(main, &pal::fill_random))
        .transpose()
}

pub fn find(id: &Id) -> Found<()> {
    match KEYS.lock().find(id) {
        Found::Key(_) => Found::Key(()),
        Found::Later => Found::Later,
        Found::Unreadable => Found::Unreadable,
        Found::Nothing => Found::Nothing,
    }
}

pub fn open(name: &str, head: &[u8]) -> Result<Sealed, Closed> {
    KEYS.lock().open(name, head)
}

/// See [`cranos_runtime::store_keys::Keys::has_old_system`].
pub fn has_old_system() -> bool {
    KEYS.lock().has_old_system()
}

pub fn old_system_left() {
    KEYS.lock().old_system_left();
}

/// See [`cranos_runtime::store_keys::Keys::is_behind_old`].
pub fn is_behind_old(id: &Id) -> bool {
    KEYS.lock().is_behind_old(id)
}

/// See [`cranos_runtime::store_keys::Keys::old_end`].
pub fn old_end() -> Option<Older> {
    KEYS.lock().old_end()
}

/// [`super::write`] can write the keys now.
pub fn is_ready() -> bool {
    KEYS.lock().is_ready()
}
