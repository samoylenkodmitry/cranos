//! Overwrites the old memory of programs that keep none. See [`cranos_runtime::kept_memory`].
//!
//! The index on the disk stays true at each step:
//! 1. The entries of these programs leave the index. It says that a wipe runs. Flush.
//! 2. Zeros go to all free blocks. A copy that a program replaced or used lies there. Flush.
//! 3. The index says that the wipe ended. Flush.
//!
//! After a restart in the middle, step 2 begins anew. A new copy goes first. The wipe then drops its
//! command. The drive ends a command that it has before the next one, so zeros never land on a copy.

use super::save::{self, Output};
use super::{LOADS, STORE, cancel_prefetch_for, write_index};
use crate::sync::SpinMutex;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::checkpoint;
use cranos_runtime::kept_memory::Rules;

/// One step gives this many bytes to the disk.
const PIECE: usize = 512 * 1024;
/// A flush after so many bytes stays short.
const FLUSH_BYTES: u64 = 256 << 20;
/// A disk that refuses the zeros gets no more of them in this boot.
const TRIES: u64 = 3;

type Work = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

static RULES: SpinMutex<Rules> = SpinMutex::new(Rules::unknown());
static WORK: SpinMutex<Option<Work>> = SpinMutex::new(None);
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
    let rules = RULES.lock().clone();
    let due = STORE.lock().as_ref().is_some_and(|store| store.index.needs_wipe(&rules));
    if !due {
        *SETTLED.lock() = now;
    }
    due
}

/// Does one short step. Returns false when it has nothing to do.
pub(super) fn step() -> bool {
    let work = WORK.lock().take();
    let mut work = match work {
        Some(work) => work,
        None if FAILED.load(Ordering::Relaxed) < TRIES && is_due() => Box::pin(wipe()),
        None => return false,
    };
    match work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => *WORK.lock() = Some(work),
        Poll::Ready(Ok(())) => FAILED.store(0, Ordering::Relaxed),
        Poll::Ready(Err(error)) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
            crate::kprintln!("[vm-snapshot-store] old memory of a program stays on the disk: {error}");
        }
    }
    true
}

async fn wipe() -> Result<(), String> {
    let mut out = Output::open().await?;
    let rules = RULES.lock().clone();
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
    let zeros = vec![0; PIECE];
    let mut unflushed = 0;
    loop {
        // A start that reads its memory has the disk for itself.
        while LOADS.load(Ordering::Acquire) > 0 {
            checkpoint().await;
        }
        let free = out.store(|store| store.index.next_free(store.capacity, at, PIECE as u64))?;
        let Some((place, len)) = free else { break };
        out.write(place, &zeros[..len as usize]).await?;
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
