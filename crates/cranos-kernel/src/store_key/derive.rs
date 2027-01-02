use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_hda_i2c_pci_boot_hotpath::store_key_elapsed_ms;
use cranos_runtime::lock::{self, Derive, Typed};
use cranos_runtime::sealed::Key;

use crate::cpu::now_nanos;
use crate::spare_work::{self, Work};
use crate::{kprintln, pal};

use super::state::KEYS;

const PIECE_NS: u64 = 500_000;
const TRY_NS: u64 = 50_000;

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

/// A person typed a password from before.
pub fn typed_old(typed: &Typed) {
    let works = KEYS.lock().typed_old(typed);
    if !works.is_empty() {
        let now = now_nanos();
        let mut tasks = Vec::with_capacity(works.len());
        for (number, work) in works {
            tasks.push(derive(number, work, now));
        }
        spare_work::give(tasks);
    }
}

/// The person left the page for the password from before.
pub fn drop_old() {
    KEYS.lock().drop_old();
}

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
