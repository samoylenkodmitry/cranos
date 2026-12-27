//! Overwrites the old memory of programs that keep none. See [`cranos_runtime::kept_memory`].
//!
//! The index on the disk stays true at each step:
//! 1. The entries of these programs leave the index. It says that a wipe runs. Flush.
//! 2. Zeros go to all free blocks. A copy that a program replaced or used lies there. Flush.
//! 3. The index says that the wipe ended. Flush.
//!
//! A copy that leaves the index also loses its head. The head of a copy with a password has its key, so nobody can
//! open the rest any more. A power cut before that leaves the head on the disk until another copy takes its place.
//!
//! After a restart in the middle, step 2 begins anew. A new copy goes first. The wipe then drops its
//! command. The drive ends a command that it has before the next one, so zeros never land on a copy.

use super::save::{self, Output};
use super::{LOADS, STORE, cancel_prefetch_for, changes_after_fault, close, write_index};
use crate::sync::SpinMutex;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::checkpoint;
use cranos_runtime::kept_memory::Rules;
use cranos_runtime::sealed;

/// One step gives this many bytes to the disk.
const PIECE: usize = 512 * 1024;
/// A flush after so many bytes stays short.
const FLUSH_BYTES: u64 = 256 << 20;
/// A disk that refuses the zeros gets no more of them in this boot.
const TRIES: u64 = 3;

type Work = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

struct Running {
    /// The number of its store.
    number: u64,
    /// It only clears the heads of removed copies.
    is_short: bool,
    work: Work,
}

static RULES: SpinMutex<Rules> = SpinMutex::new(Rules::unknown());
static WORK: SpinMutex<Option<Running>> = SpinMutex::new(None);
/// The number of the store and the end of the zeros in it.
static WIPED: SpinMutex<(u64, u64)> = SpinMutex::new((u64::MAX, 0));
/// The store with this number needs no wipe after so many changes.
static SETTLED: SpinMutex<Option<(u64, u64)>> = SpinMutex::new(None);
static FAILED: AtomicU64 = AtomicU64::new(0);

/// Returns false for a copy that CranOS must neither make nor use.
pub fn allows(key: &str) -> bool {
    RULES.lock().allows(key)
}

/// Takes the choice of the person. A copy that is not allowed any more never reaches the disk or a start.
pub fn set_rules(rules: Rules) {
    save::cancel_all(|key| !rules.allows(key));
    cancel_prefetch_for(|key| !rules.allows(key));
    *RULES.lock() = rules;
    *SETTLED.lock() = None;
    FAILED.store(0, Ordering::Relaxed);
    stop();
}

/// The choice of the person, and the copies from before the password.
fn rules() -> Rules {
    let mark = close::mark();
    RULES.lock().clone().with_mark(mark)
}

/// The mark of [`close::mark`] can be a new one.
pub(super) fn look_again() {
    *SETTLED.lock() = None;
}

/// The heads of some removed copies are still on the disk.
pub(super) fn has_heads() -> bool {
    FAILED.load(Ordering::Relaxed) < TRIES && STORE.lock().as_ref().is_some_and(|store| !store.left.is_empty())
}

/// The heads stay on the disk.
pub(super) fn leave_heads() {
    if let Some(store) = STORE.lock().as_mut() {
        store.left.clear();
    }
}

/// Ends the current command. A later step goes on behind the last zeros.
pub(super) fn stop() {
    drop(WORK.lock().take());
}

/// Returns true while the disk can have old memory of a program that keeps none.
pub fn is_due() -> bool {
    // The index changes in the RAM first. The work ends with the change on the disk.
    if WORK.lock().is_some() {
        return true;
    }
    let settled = *SETTLED.lock();
    let now = STORE.lock().as_ref().map(|store| (store.number, store.changes));
    if now.is_none() || now == settled {
        return false;
    }
    let rules = rules();
    let due = STORE.lock().as_ref().is_some_and(|store| store.index.needs_wipe(&rules));
    if !due {
        *SETTLED.lock() = now;
    }
    due
}

/// The disk refused the zeros too often, so no wipe runs any more.
pub(super) fn has_failed() -> bool {
    FAILED.load(Ordering::Relaxed) >= TRIES && is_due()
}

fn begin(is_ending: bool) -> Option<Running> {
    let number = STORE.lock().as_ref()?.number;
    let is_short = has_heads();
    let work: Work = if is_short {
        Box::pin(clear_heads())
    } else if !is_ending && FAILED.load(Ordering::Relaxed) < TRIES && is_due() {
        Box::pin(wipe())
    } else {
        return None;
    };
    Some(Running { number, is_short, work })
}

/// Does one short step. Returns false when it has nothing to do. `is_ending`: the computer restarts soon. This
/// waits for the heads. The wipe of all free blocks takes long, so the next boot does it.
pub(super) fn step(is_ending: bool) -> bool {
    let running = WORK.lock().take().filter(|running| running.is_short || !is_ending);
    let Some(mut running) = running.or_else(|| begin(is_ending)) else { return false };
    let number = running.number;
    match running.work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => *WORK.lock() = Some(running),
        Poll::Ready(Ok(())) => FAILED.store(0, Ordering::Relaxed),
        Poll::Ready(Err(_)) if changes_after_fault(number).is_none() => {}
        Poll::Ready(Err(error)) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
            crate::kprintln!("[vm-snapshot-store] old memory of a program stays on the disk: {error}");
        }
    }
    true
}

async fn wait_for_loads() {
    // A start that reads its memory has the disk for itself.
    while LOADS.load(Ordering::Acquire) > 0 {
        checkpoint().await;
    }
}

async fn clear_heads() -> Result<(), String> {
    let mut out = Output::open().await?;
    let mut done = Vec::new();
    while let Some(at) = out.store(|store| store.left.iter().find(|place| !done.contains(*place)).copied())? {
        wait_for_loads().await;
        // After a failed flush the disk can name a copy that the RAM does not know.
        write_index(out.number).await.map_err(String::from)?;
        if !out.store(|store| store.saved == store.changes)? {
            continue;
        }
        let head = (at, sealed::PREFIX as u64);
        // Another copy can have this place now.
        if out.store(|store| store.index.next_free(store.capacity, at, head.1) == Some(head))? {
            out.write(at, &[0; sealed::PREFIX]).await?;
        }
        done.push(at);
    }
    out.flush().await?;
    // The last eject before a restart waits until here.
    out.store(|store| store.left.retain(|place| !done.contains(place)))
}

async fn wipe() -> Result<(), String> {
    let mut out = Output::open().await?;
    let rules = rules();
    // A new copy can end this work at each `await`. The index and the start of the zeros change together.
    let removed = out.store(|store| {
        let removed = store.index.begin_wipe(&rules)?;
        store.changes += 1;
        *WIPED.lock() = (store.number, 0);
        Some(removed)
    })?;
    for key in removed.iter().flatten() {
        crate::kprintln!("[vm-snapshot-store] '{key}' keeps no memory, so its copy goes away");
    }
    // No index on the disk may name a copy with zeros.
    write_index(out.number).await.map_err(String::from)?;
    let mut at = Some(*WIPED.lock()).filter(|(number, _)| *number == out.number).map_or(0, |(_, at)| at);
    let mut zeros: Option<Vec<u8>> = None;
    let mut unflushed = 0;
    loop {
        wait_for_loads().await;
        let free = out.store(|store| store.index.next_free(store.capacity, at, PIECE as u64))?;
        let Some((place, len)) = free else { break };
        let zeros_buf = zeros.get_or_insert_with(|| vec![0; PIECE]);
        out.write(place, &zeros_buf[..len as usize]).await?;
        at = place + len;
        *WIPED.lock() = (out.number, at);
        unflushed += len;
        if unflushed >= FLUSH_BYTES {
            out.flush().await?;
            unflushed = 0;
        }
    }
    out.flush().await?;
    out.change_index(|store| store.index.wiping = false).await?;
    crate::kprintln!("[vm-snapshot-store] no old memory of a program without copies is on the disk");
    Ok(())
}
