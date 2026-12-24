//! The time between two passes of the main loop. In this time the desktop takes no input and shows no
//! picture. The desktop core also mixes the sound.
use core::sync::atomic::{AtomicU64, Ordering};

static LAST_NS: AtomicU64 = AtomicU64::new(0);
static LONGEST_NS: AtomicU64 = AtomicU64::new(0);
/// The desktop core waited this long for disks and for the storage service in this pass.
static DISK_NS: AtomicU64 = AtomicU64::new(0);
static LONGEST_DISK_NS: AtomicU64 = AtomicU64::new(0);

/// Marks the start of a pass.
pub fn mark() {
    let now = crate::cpu::now_nanos();
    let last = LAST_NS.swap(now, Ordering::Relaxed);
    if last != 0 {
        LONGEST_NS.fetch_max(now.saturating_sub(last), Ordering::Relaxed);
    }
    LONGEST_DISK_NS.fetch_max(DISK_NS.swap(0, Ordering::Relaxed), Ordering::Relaxed);
}

/// A wait for a disk. It lasts until the drop of this value.
#[must_use]
pub struct DiskWait(u64);

pub fn disk_wait() -> DiskWait {
    DiskWait(crate::cpu::now_nanos())
}

impl Drop for DiskWait {
    fn drop(&mut self) {
        DISK_NS.fetch_add(crate::cpu::now_nanos().saturating_sub(self.0), Ordering::Relaxed);
    }
}

/// Returns the longest pass since the last call and the longest wait for the disks in one pass.
/// `GET /desktop/pause` uses it.
pub fn take_longest_us() -> (u64, u64) {
    let take = |longest: &AtomicU64| longest.swap(0, Ordering::Relaxed) / 1_000;
    (take(&LONGEST_NS), take(&LONGEST_DISK_NS))
}
