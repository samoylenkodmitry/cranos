use cranos_boot_info::board_key::{BoardKey, wipe};
use cranos_runtime::sealed::{Key, MainKey};
use cranos_runtime::store_keys::Keys;

use crate::kprintln;
use crate::sync::SpinMutex;

pub(super) static KEYS: SpinMutex<Keys> = SpinMutex::new(Keys::new());

/// Takes the key from the memory of the loader. No other processor runs yet.
pub fn take(place: &mut BoardKey) {
    let key = place.take().map(|(id, mut secret)| {
        let key = Key::take(&mut secret);
        wipe(&mut secret);
        MainKey { id, key }
    });
    match key {
        Some(_) => kprintln!("[store-key] the firmware keeps a key for the saved systems"),
        None => kprintln!("[store-key] the firmware keeps no key for the saved systems"),
    }
    KEYS.lock().set_board(key);
}

/// The key of the firmware is there, and a computer without a password uses it.
pub fn has_board_key() -> bool {
    KEYS.lock().has_board()
}

pub(crate) fn move_to_handoff(place: &mut BoardKey) {
    *place = BoardKey::NONE;
    let Some(mut main) = KEYS.try_lock().and_then(|mut keys| keys.leave()) else {
        return;
    };
    let mut secret = main.key.take_raw();
    place.place(main.id, &mut secret);
}
