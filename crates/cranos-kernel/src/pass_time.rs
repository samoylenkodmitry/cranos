//! The time between two passes of the main loop. In this time the desktop takes no input and shows no
//! picture. The desktop core also mixes the sound.
use core::sync::atomic::{AtomicU64, Ordering};

static LAST_NS: AtomicU64 = AtomicU64::new(0);
static LONGEST_NS: AtomicU64 = AtomicU64::new(0);

/// Marks the start of a pass.
pub fn mark() {
    let now = crate::cpu::now_nanos();
    let last = LAST_NS.swap(now, Ordering::Relaxed);
    if last != 0 {
        LONGEST_NS.fetch_max(now.saturating_sub(last), Ordering::Relaxed);
    }
}

/// Returns the longest time since the last call. `GET /desktop/pause` uses it.
pub fn take_longest_us() -> u64 {
    LONGEST_NS.swap(0, Ordering::Relaxed) / 1_000
}
