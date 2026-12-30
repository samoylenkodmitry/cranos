use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::memory_check::{Found, Memory, check};

use crate::smp;

pub(super) const EMPTY: u8 = 0;
pub(super) const READY: u8 = 1;
const RUNS: u8 = 2;
const STOPS: u8 = 3;
pub(super) const STOPPED: u8 = 4;
pub(super) const DONE: u8 = 5;

static STATE: AtomicU8 = AtomicU8::new(EMPTY);
static CORE: AtomicUsize = AtomicUsize::new(0);
static START: AtomicU64 = AtomicU64::new(0);
static END: AtomicU64 = AtomicU64::new(0);
static LISTED: AtomicBool = AtomicBool::new(false);

struct Answer(UnsafeCell<Option<Found>>);
// SAFETY: The core of the block writes it in `RUNS`. The desktop core reads it in `DONE`.
unsafe impl Sync for Answer {}
static ANSWER: Answer = Answer(UnsafeCell::new(None));

/// Ends the check of the block when it overlaps `start..end`. The caller gives this memory to a new
/// owner and holds the lock of its allocator. The wait ends after one step of the check.
#[inline]
pub fn take_back(start: u64, end: u64) {
    if matches!(STATE.load(Ordering::SeqCst), READY | RUNS | STOPS)
        && start < END.load(Ordering::Acquire)
        && START.load(Ordering::Acquire) < end
    {
        stop();
    }
}

/// Ends the check of a block from the list of returned memory.
#[inline]
pub fn take_back_listed() {
    if matches!(STATE.load(Ordering::SeqCst), READY | RUNS | STOPS)
        && LISTED.load(Ordering::Acquire)
    {
        stop();
    }
}

#[cold]
pub(super) fn stop() {
    loop {
        let change =
            |from, to| STATE.compare_exchange(from, to, Ordering::SeqCst, Ordering::SeqCst);
        match STATE.load(Ordering::SeqCst) {
            READY => _ = change(READY, STOPPED),
            RUNS => _ = change(RUNS, STOPS),
            STOPS => smp::cpu_relax(),
            _ => return,
        }
    }
}

pub(super) fn state() -> u8 {
    STATE.load(Ordering::SeqCst)
}

pub(super) fn arm(core: usize, start: u64, end: u64, listed: bool) {
    START.store(start, Ordering::Release);
    END.store(end, Ordering::Release);
    LISTED.store(listed, Ordering::Release);
    CORE.store(core, Ordering::Release);
    STATE.store(READY, Ordering::SeqCst);
}

pub(super) fn take_result(state: u8) -> ((u64, u64), Option<Found>) {
    let block = (START.load(Ordering::Acquire), END.load(Ordering::Acquire));
    let found = if state == DONE {
        unsafe { (*ANSWER.0.get()).take() }
    } else {
        None
    };
    STATE.store(EMPTY, Ordering::SeqCst);
    (block, found)
}

struct Module;

impl Memory for Module {
    #[inline(always)]
    fn write(&mut self, address: u64, value: u64) {
        // Past the cache, so the later read has to ask the memory module.
        unsafe { core::arch::x86_64::_mm_stream_si64(address as *mut i64, value as i64) }
    }

    fn settle(&mut self) {
        unsafe { core::arch::x86_64::_mm_mfence() }
    }

    #[inline(always)]
    fn read(&mut self, address: u64) -> u64 {
        unsafe { (address as *const u64).read_volatile() }
    }
}

/// A sleeping core must stay awake for its block.
#[inline]
pub fn waits_for(core: usize) -> bool {
    STATE.load(Ordering::SeqCst) == READY && CORE.load(Ordering::Acquire) == core
}

/// Checks the block of this core. The core leaves it when `is_free` returns `false`.
pub fn run(core: usize, mut is_free: impl FnMut() -> bool) {
    if !waits_for(core)
        || STATE
            .compare_exchange(READY, RUNS, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
    {
        return;
    }
    let (start, end) = (START.load(Ordering::Acquire), END.load(Ordering::Acquire));
    let found = check(&mut Module, start, end, || {
        STATE.load(Ordering::SeqCst) == RUNS && is_free()
    });
    let result = if found.is_some() { DONE } else { STOPPED };
    unsafe { *ANSWER.0.get() = found };
    STATE.store(result, Ordering::SeqCst);
}
