use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::lock::{self, Derive, Disk, Key, Screen, Task, Typed};
use cranos_runtime::store_keys::Older;

use crate::store_key::{self, file};
use crate::sync::SpinMutex;
use crate::{cpu, fat32, kprintln};

const KEY_PATH: &str = "/esp/EFI/cranos/LOCK.KEY";
const COPY_PATH: &str = "/esp/EFI/cranos/LOCK.BAK";
const ATTEMPTS_PATH: &str = "/esp/EFI/cranos/LOCKTRY.DAT";
const MAX_FILE: usize = 256;
const WORK_NS: u64 = 4_000_000;

pub(super) static SCREEN: SpinMutex<Screen> = SpinMutex::new(Screen::new());
static SHOWN: AtomicBool = AtomicBool::new(false);
static LOCKED: AtomicBool = AtomicBool::new(false);

pub(super) struct Files;

impl Disk for Files {
    fn write_attempts(&mut self, count: u32) -> Result<(), String> {
        fat32::write_file_safe(ATTEMPTS_PATH, &lock::encode_attempts(count))
            .map(|_| ())
            .map_err(|error| {
                kprintln!("[lock] {ATTEMPTS_PATH}: {error}");
                String::from(error)
            })
    }

    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
        store_key::write(key)
    }

    fn typed(&mut self, typed: &Typed, key: &Key) {
        store_key::typed(typed, key);
    }

    fn checked(&mut self, right: bool) {
        store_key::checked(right);
    }

    fn typed_new(&mut self, typed: &Typed, rounds: u32) {
        store_key::typed_new(typed, rounds);
    }

    fn is_ready(&mut self) -> bool {
        store_key::is_ready()
    }

    fn typed_old(&mut self, typed: &Typed) {
        store_key::typed_old(typed);
    }

    fn old_end(&mut self) -> Option<Older> {
        store_key::old_end()
    }
}

fn read(path: &str) -> Result<Vec<u8>, &'static str> {
    fat32::read_complete(path, MAX_FILE)
}

/// Reads the password before the first picture of the desktop.
pub fn restore() {
    let (key, copy, attempts) = (read(KEY_PATH), read(COPY_PATH), read(ATTEMPTS_PATH));
    let protection = lock::protection(file(&key), file(&copy));
    store_key::restore(&protection);
    with(|screen| {
        *screen = Screen::at_start(
            protection,
            lock::decode_attempts(file(&attempts)),
            cpu::now_nanos(),
        )
    });
}

pub(super) fn with<T>(run: impl FnOnce(&mut Screen) -> T) -> T {
    let mut screen = SCREEN.lock();
    let result = run(&mut screen);
    LOCKED.store(screen.is_locked(), Ordering::Release);
    if SHOWN.swap(screen.is_shown(), Ordering::AcqRel) && !screen.is_shown() {
        // A person can leave the page before the answer.
        store_key::drop_old();
    }
    result
}

/// The screen covers the desktop, for the lock or for a change of the password.
pub fn is_shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

pub fn is_locked() -> bool {
    LOCKED.load(Ordering::Acquire)
}

pub fn has_password() -> bool {
    SCREEN.lock().has_password()
}

/// Locks the desktop. A computer without a password stays open and gives `false`.
pub fn lock() -> bool {
    with(Screen::lock)
}

/// Opens the page that sets, changes or removes the password.
pub fn open(task: Task) {
    const SAMPLE: u32 = 20_000;
    let began = cpu::now_nanos();
    core::hint::black_box(Derive::new(b"sample", b"salt", SAMPLE).step(SAMPLE));
    let rounds = lock::rounds_for(SAMPLE, cpu::now_nanos().saturating_sub(began));
    let salt = crate::pal::random();
    store_key::drop_new();
    with(|screen| screen.open(task, salt, rounds));
}

/// Does a part of a running check, and of the work on the keys behind the password. Returns `true` while more is
/// to do.
pub fn work() -> bool {
    let checks = is_shown()
        && with(|screen| {
            let until = cpu::now_nanos() + WORK_NS;
            let mut now = cpu::now_nanos();
            while screen.has_work(now) && now < until {
                screen.work(2_000, now, &mut Files);
                now = cpu::now_nanos();
                if screen.waits_for_keys() {
                    // Another processor or a later pass has to end its part first.
                    break;
                }
            }
            screen.has_work(now)
        });
    store_key::step() | checks
}
