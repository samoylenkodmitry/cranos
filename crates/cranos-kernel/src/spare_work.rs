//! Work for a processor that has nothing else to do. The desktop core gives the work and goes on. Later it
//! looks at the result in a memory that both share.
//!
//! A piece of work takes less than 1 ms. A processor looks at its other duties between two pieces. The
//! processors of the guests take no work from here. A computer without a free processor does the work on
//! the desktop core, in short steps.
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::sync::SpinMutex;

/// One piece. It returns the rest of the work.
pub struct Work(Box<dyn FnOnce() -> Option<Work> + Send>);

impl Work {
    pub fn new(work: impl FnOnce() -> Option<Work> + Send + 'static) -> Self {
        Self(Box::new(work))
    }
}

static QUEUE: SpinMutex<VecDeque<Work>> = SpinMutex::new(VecDeque::new());
static WAITING: AtomicUsize = AtomicUsize::new(0);
static OPEN: AtomicUsize = AtomicUsize::new(0);

pub fn give(works: Vec<Work>) {
    if works.is_empty() {
        return;
    }
    OPEN.fetch_add(works.len(), Ordering::AcqRel);
    put(|queue| queue.extend(works));
    crate::smp::wake_for_spare_work(WAITING.load(Ordering::SeqCst));
}

fn put(change: impl FnOnce(&mut VecDeque<Work>)) {
    let mut queue = QUEUE.lock();
    change(&mut queue);
    WAITING.store(queue.len(), Ordering::SeqCst);
}

/// A piece waits for a processor.
pub fn waits() -> bool {
    WAITING.load(Ordering::SeqCst) > 0
}

/// Some work has no end yet.
pub fn is_busy() -> bool {
    OPEN.load(Ordering::Acquire) > 0
}

/// Does the work until nothing waits or `is_free` returns `false`. Returns `true` after some work.
pub fn run(mut is_free: impl FnMut() -> bool) -> bool {
    let mut worked = false;
    while waits() && is_free() {
        let mut next = None;
        put(|queue| next = queue.pop_front());
        let Some(mut work) = next else { break };
        worked = true;
        loop {
            match (work.0)() {
                // Keep the continuation hot in this core's cache while it stays free.
                Some(rest) if is_free() => work = rest,
                Some(rest) => {
                    put(|queue| queue.push_front(rest));
                    break;
                }
                None => {
                    OPEN.fetch_sub(1, Ordering::AcqRel);
                    break;
                }
            }
        }
    }
    worked
}

/// The desktop core does the work until this time when no other processor can do it.
pub fn help(limit: u64) {
    if waits() && crate::smp::sleeping_core().is_none() {
        run(|| crate::cpu::now_nanos() < limit);
    }
}
