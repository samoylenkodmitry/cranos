//! The key for the memory of a started system on the disk.
//!
//! Without a password of CranOS the key comes from a variable of the firmware, see
//! [`cranos_boot_info::board_key`]. With a password CranOS keeps no such copy yet, because a key without the
//! password would open the sign-in of the person.

use cranos_boot_info::board_key::{self, BoardKey, RETIRE_FILE, wipe};
use cranos_runtime::sealed::{Key, MainKey, Save, Sealed, Wrong};

use crate::sync::SpinMutex;
use crate::{fat32, kprintln, pal};

static BOARD: SpinMutex<Option<MainKey>> = SpinMutex::new(None);

/// Takes the key from the memory of the loader. No other processor runs yet.
pub fn take(place: &mut BoardKey) {
    let key = place.take().map(|(id, mut secret)| {
        let key = Key::take(&mut secret);
        wipe(&mut secret);
        MainKey { id, key }
    });
    match key {
        Some(_) => kprintln!("[store-key] the firmware keeps a key for the saved systems"),
        None => kprintln!("[store-key] the firmware keeps no key, so no started system goes to the disk"),
    }
    *BOARD.lock() = key;
}

/// CranOS can keep a started system on the disk.
pub fn is_there() -> bool {
    !crate::lock_screen::has_password() && BOARD.lock().is_some()
}

/// A computer with a password needs no key without one.
pub fn forget() {
    *BOARD.lock() = None;
}

/// Moves the live board key into the outgoing warm-handoff `BootInfoV2` and wipes the
/// current kernel's copy so at most one live copy exists across the transition.
pub(crate) fn move_to_handoff(place: &mut BoardKey) {
    *place = BoardKey::NONE;
    if crate::lock_screen::has_password() {
        return;
    }
    if let Some(mut main) = BOARD.lock().take() {
        let mut raw = main.key.take_raw();
        place.place(main.id, &mut raw);
    }
}

pub fn new_save() -> Result<Save, &'static str> {
    if crate::lock_screen::has_password() {
        return Err("a password protects this computer");
    }
    let board = BOARD.lock();
    let main = board.as_ref().ok_or("the firmware keeps no key")?;
    Save::new(main, &pal::fill_random)
}

pub fn open(name: &str, head: &[u8]) -> Result<Sealed, Wrong> {
    if crate::lock_screen::has_password() {
        return Err(Wrong::Key);
    }
    let board = BOARD.lock();
    let main = board.as_ref().ok_or(Wrong::Key)?;
    Sealed::open(name, main, head)
}

/// Asks the loader for another key at the next start. Until then CranOS saves no system. Old blocks on the
/// drive then have no key any more.
pub fn retire() -> Result<(), &'static str> {
    let mut board = BOARD.lock();
    let Some(main) = board.as_ref() else { return Ok(()) };
    let path = alloc::format!("/esp/EFI/cranos/{RETIRE_FILE}");
    fat32::write_file_safe(&path, &board_key::retire(&main.id))?;
    *board = None;
    kprintln!("[store-key] the next start makes a new key for the saved systems");
    Ok(())
}
