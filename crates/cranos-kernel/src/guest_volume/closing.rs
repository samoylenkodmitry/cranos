use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::nvme;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::Id;

use super::grant::Grant;

static CLOSING: SpinMutex<Vec<Closing>> = SpinMutex::new(Vec::new());
static HAS_CLOSING: AtomicBool = AtomicBool::new(false);
pub(super) const CLOSE_WAIT: u64 = 12_000_000_000;

struct Closing {
    grant: Grant,
    flush: nvme::Job,
}

impl Closing {
    fn poll(&mut self) -> bool {
        let Some((disk, result)) = self.flush.poll() else {
            return false;
        };
        let Err(error) = result else {
            return true;
        };
        if disk.is_recovering() {
            // A slow drive can still finish its command. Then it still has the earlier writes.
            self.flush = nvme::Job::flush(disk);
            return false;
        }
        crate::kprintln!(
            "[home] nvme{}: the last writes of a closed volume may be lost: {error}",
            disk.index
        );
        true
    }
}

pub(super) fn enqueue_closing(grant: Grant, flush: nvme::Job) {
    CLOSING.lock().push(Closing { grant, flush });
    HAS_CLOSING.store(true, Ordering::Release);
}

/// Advances the last flush of each closed volume. The desktop core calls this in its loop.
pub fn poll_closing() {
    if !HAS_CLOSING.load(Ordering::Acquire) {
        return;
    }
    let mut closing = {
        let mut guard = CLOSING.lock();
        if guard.is_empty() {
            HAS_CLOSING.store(false, Ordering::Release);
            return;
        }
        core::mem::take(&mut *guard)
    };
    closing.retain_mut(|volume| !volume.poll());
    let mut guard = CLOSING.lock();
    if !closing.is_empty() {
        guard.append(&mut closing);
    }
    HAS_CLOSING.store(!guard.is_empty(), Ordering::Release);
}

/// Returns true while a closed volume still saves its last changes.
pub fn is_closing() -> bool {
    HAS_CLOSING.load(Ordering::Acquire) && !CLOSING.lock().is_empty()
}

/// Waits for the last flush of a program that used this volume before.
pub async fn closed(id: Id) -> Result<(), &'static str> {
    let limit = crate::cpu::now_nanos() + CLOSE_WAIT;
    while CLOSING.lock().iter().any(|volume| volume.grant.id == id) {
        if crate::cpu::now_nanos() >= limit {
            return Err("the last program still saves its files to this Linux home");
        }
        cranos_runtime::checkpoint().await;
    }
    Ok(())
}
