//! The keys for saved memory on the disk. The rules are in [`cranos_runtime::store_keys`].
//!
//! Without a password the key for the started systems comes from a variable of the firmware, see
//! [`cranos_boot_info::board_key`]. With a password the file `STORE.KEY` has the keys, and the password opens
//! them. This needs a second PBKDF2. A free processor does it while the lock screen checks the password. A
//! computer without a free processor does it on the desktop core, a short part in each pass.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_boot_info::board_key::{self, BoardKey, wipe};
use cranos_runtime::checkpoint;
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    STORE_KEY_FOLDER, STORE_KEY_RETIRE_PATH, map_store_key_read, store_key_elapsed_ms,
    store_key_path,
};
use cranos_runtime::lock::{self, Derive, File, Protection, Typed};
use cranos_runtime::sealed::{Key, MainKey, Save, Sealed};
use cranos_runtime::store_keys::{Closed, Found, Id, Keys, MAX_FILE, Name, Older, Outside, Write};
pub use cranos_runtime::store_keys::{Kind, State};

use crate::cpu::now_nanos;
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;
use crate::{fat32, kprintln, pal};

const FOLDER: &str = STORE_KEY_FOLDER;
/// One piece of a PBKDF2 for a free processor.
const PIECE_NS: u64 = 500_000;
/// The pause between two tries for the lock of the keys.
const TRY_NS: u64 = 50_000;
/// The desktop core gives this time of each pass to a PBKDF2 when no other processor is free.
const HELP_NS: u64 = 2_000_000;

type Writes = Pin<Box<dyn Future<Output = usize> + Send>>;

/// The desktop core takes this lock behind the one of the lock screen.
static KEYS: SpinMutex<Keys> = SpinMutex::new(Keys::new());
/// The files of an unlock on their way to the disk.
static WRITES: SpinMutex<Option<Writes>> = SpinMutex::new(None);

/// See [`forget_old`].
static FORGET: AtomicBool = AtomicBool::new(false);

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

/// The next kernel starts without the firmware. All keys leave the memory of this one, see [`Keys::leave`]. No other
/// processor runs any more. One of them can have stopped with this lock while it worked on a typed password. The next
/// kernel then gets no key, and a computer with a password needs none here.
pub(crate) fn move_to_handoff(place: &mut BoardKey) {
    *place = BoardKey::NONE;
    let Some(mut main) = KEYS.try_lock().and_then(|mut keys| keys.leave()) else { return };
    let mut secret = main.key.take_raw();
    place.place(main.id, &mut secret);
}

fn path(name: Name) -> &'static str {
    store_key_path(name)
}

type Read = Result<Vec<u8>, &'static str>;

/// `STORE.KEY` and its copy.
fn files() -> [Read; 2] {
    [Name::StoreKey, Name::StoreCopy].map(|name| fat32::read_complete(path(name), MAX_FILE))
}

pub fn file(read: &Read) -> File<'_> {
    map_store_key_read(read, fat32::NOT_FOUND)
}

/// Reads the keys at the start of the computer.
pub fn restore(protection: &Protection) {
    let [key, copy] = files();
    let mut keys = KEYS.lock();
    let board = keys.take_board();
    *keys = Keys::at_start(file(&key), file(&copy), protection, board);
}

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
    KEYS.lock().for_save(Kind::Programs).ok().flatten().map(|main| main.id)
}

/// A new key for one save. `None`: the copy lies open, because the computer has no password.
pub async fn new_save(kind: Kind) -> Result<Option<Save>, &'static str> {
    while KEYS.lock().comes_soon() {
        checkpoint().await;
    }
    KEYS.lock().for_save(kind)?.map(|main| Save::new(main, &pal::fill_random)).transpose()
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

/// Tries a file again that the disk did not give before.
pub async fn read_again() {
    let [key, copy] = crate::read_later::read_later(files).await;
    KEYS.lock().read_again(file(&key), file(&copy));
}

/// See [`Keys::has_old_system`].
pub fn has_old_system() -> bool {
    KEYS.lock().has_old_system()
}

pub fn old_system_left() {
    KEYS.lock().old_system_left();
}

/// A person typed a password.
pub fn typed(typed: &Typed, key: &lock::Key) {
    if let Some((number, work)) = KEYS.lock().typed(typed, key, pal::random()) {
        spare_work::give(vec![derive(number, work, now_nanos())]);
    }
}

pub fn checked(right: bool) {
    KEYS.lock().checked(right);
}

/// A person typed a new password.
pub fn typed_new(typed: &Typed, rounds: u32) {
    let (number, work) = KEYS.lock().typed_new(typed, pal::random(), rounds);
    spare_work::give(vec![derive(number, work, now_nanos())]);
}

/// The person ended the change of the password.
pub fn drop_new() {
    KEYS.lock().drop_new();
}

/// See [`Keys::is_behind_old`].
pub fn is_behind_old(id: &Id) -> bool {
    KEYS.lock().is_behind_old(id)
}

/// A person typed a password from before.
pub fn typed_old(typed: &Typed) {
    let works = KEYS.lock().typed_old(typed);
    if !works.is_empty() {
        let now = now_nanos();
        spare_work::give(works.into_iter().map(|(number, work)| derive(number, work, now)).collect());
    }
}

/// The person left the page for the password from before.
pub fn drop_old() {
    KEYS.lock().drop_old();
}

/// See [`Keys::old_end`].
pub fn old_end() -> Option<Older> {
    KEYS.lock().old_end()
}

/// The person deleted copies behind a password from before, so the next [`step`] removes the keys that no copy needs
/// any more. A power cut before that leaves a door without a copy.
pub fn forget_old() {
    FORGET.store(true, Ordering::Release);
}

/// [`write`] can write the keys now.
pub fn is_ready() -> bool {
    KEYS.lock().is_ready()
}

/// One piece of a PBKDF2. Another processor does it, so it never waits for the keys during a write.
fn derive(number: u64, mut work: Derive, since: u64) -> Work {
    Work::new(move || {
        if KEYS.try_lock().is_some_and(|keys| !keys.wants(number)) {
            return None;
        }
        let end = now_nanos() + PIECE_NS;
        loop {
            if let Some(mut hash) = work.step(200) {
                return bring_key(number, Key::take(&mut hash), since);
            }
            if now_nanos() >= end {
                return Some(derive(number, work, since));
            }
        }
    })
}

/// A change of the password holds the lock during its writes to the boot disk. A silent disk ends them after some
/// seconds. This processor can have other duties, so it tries the lock again in the next piece.
fn bring_key(number: u64, key: Key, since: u64) -> Option<Work> {
    let Some(mut keys) = KEYS.try_lock() else {
        let end = now_nanos() + TRY_NS;
        while now_nanos() < end {
            core::hint::spin_loop();
        }
        return Some(Work::new(move || bring_key(number, key, since)));
    };
    keys.derived(number, key);
    drop(keys);
    kprintln!(
        "[store-key] the password gave a key after {} ms",
        store_key_elapsed_ms(since, now_nanos())
    );
    None
}

/// Works on the keys of a typed password. Returns `true` while more is to do.
pub fn step() -> bool {
    let mut writes = WRITES.lock();
    if writes.is_none() {
        let needed = if FORGET.load(Ordering::Acquire) && is_ready() {
            crate::vm_snapshot_store::needed_keys()
        } else {
            None
        };
        let mut keys = KEYS.lock();
        let forget = |keys: &mut Keys| {
            let needed = needed.filter(|_| keys.is_ready())?;
            FORGET.store(false, Ordering::Release);
            keys.forget_old(|id| needed.contains(id))
        };
        let new = keys.step(&pal::fill_random).or_else(|| forget(&mut keys));
        *writes = new.map(|new| Box::pin(bring(new)) as Writes);
        if writes.is_none() && !keys.is_deriving() {
            return false;
        }
    }
    let Some(work) = writes.as_mut() else {
        drop(writes);
        spare_work::help(now_nanos() + HELP_NS);
        return true;
    };
    let Poll::Ready(count) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else { return true };
    *writes = None;
    if KEYS.lock().written(count) {
        crate::vm_snapshot_store::look_again();
    }
    false
}

/// Writes one file after the other. Returns the number of files on the disk.
async fn bring(writes: Vec<Write>) -> usize {
    let mut count = 0;
    for (name, data) in writes {
        let written = match fat32::replace_only_later(path(name), Arc::new(data)) {
            Ok(number) => fat32::wait_result(number).await,
            Err(why) => Err(why),
        };
        if let Err(why) = written {
            kprintln!("[store-key] {}: {why}", name.text());
            break;
        }
        count += 1;
    }
    count
}

struct BootDisk;

impl Outside for BootDisk {
    fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String> {
        fat32::replace_only(path(name), data).map_err(|why| {
            kprintln!("[store-key] {}: {why}", name.text());
            String::from(why)
        })
    }

    /// Asks the loader for another key at the next start. Old blocks on the drive then have no key any more.
    fn retire(&mut self, board: &Id) -> Result<(), String> {
        fat32::write_file_safe(STORE_KEY_RETIRE_PATH, &board_key::retire(board))?;
        kprintln!("[store-key] the next start makes a new key for the saved systems");
        Ok(())
    }
}

/// Changes the password of the computer and closes the keys with it. `None` removes the password.
pub fn write(key: Option<&lock::Key>) -> Result<(), String> {
    // A new stick without a file of settings has no such folder. The writes report a failure.
    let _ = fat32::ensure_dir(FOLDER);
    KEYS.lock().write(key, &pal::fill_random, &mut BootDisk)
}
