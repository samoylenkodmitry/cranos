use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_boot_info::board_key;
use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::{
    STORE_KEY_FOLDER, STORE_KEY_RETIRE_PATH, map_store_key_read, store_key_path,
};
use cranos_runtime::lock::{self, File, Protection};
use cranos_runtime::store_keys::{Id, Keys, MAX_FILE, Name, Outside, Write};

use crate::cpu::now_nanos;
use crate::spare_work;
use crate::sync::SpinMutex;
use crate::{fat32, kprintln, pal};

use super::queries::is_ready;
use super::state::KEYS;

const FOLDER: &str = STORE_KEY_FOLDER;
const HELP_NS: u64 = 2_000_000;

type Writes = Pin<Box<dyn Future<Output = usize> + Send>>;
type Read = Result<Vec<u8>, &'static str>;

static WRITES: SpinMutex<Option<Writes>> = SpinMutex::new(None);
static FORGET: AtomicBool = AtomicBool::new(false);

fn path(name: Name) -> &'static str {
    store_key_path(name)
}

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

/// Tries a file again that the disk did not give before.
pub async fn read_again() {
    let [key, copy] = crate::read_later::read_later(files).await;
    KEYS.lock().read_again(file(&key), file(&copy));
}

/// The person deleted copies behind a password from before, so the next [`step`] removes the keys that no copy needs
/// any more. A power cut before that leaves a door without a copy.
pub fn forget_old() {
    FORGET.store(true, Ordering::Release);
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
    let Poll::Ready(count) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        return true;
    };
    *writes = None;
    if KEYS.lock().written(count) {
        crate::vm_snapshot_store::look_again();
    }
    false
}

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
