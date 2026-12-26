//! Closes the copies from the time before the password of the computer (#415 point 110).
//!
//! Such a copy lies open, or its main key lay open for some time. CranOS does this work when no program starts and
//! no other copy is on its way:
//! 1. The copy goes to a free place with a new key, one chunk after the other. Flush.
//! 2. The entry in the index changes to the new place. Flush. A power cut before that leaves the old copy, a
//!    later one the new copy.
//! 3. After the last copy the index gets a mark for the present main key. This starts a wipe of all free blocks, see
//!    [`super::wipe`]. They can have the old copies.
//!
//! A copy without a free place stays where it is, and CranOS tries it again after the next change of the store. A
//! save ends this work. It begins again with the first old copy, and each try takes a new key.
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::kept_memory;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    close_work_is_known, write_close_mark_text_into, write_close_open_copies_msg_into,
};
use cranos_runtime::packed_chunk::BLOCK;
use cranos_runtime::sealed::{self, Block};
use cranos_runtime::store_keys::{Found, Id, Kind};
use cranos_runtime::vm_snapshot::{SnapshotStoreSlot, encode_manifest, has_disk_magic};
use sha2::{Digest, Sha256};

use super::load::{Header, header_len};
use super::save::{FLUSH_BYTES, Output, PIECE};
use super::{LOADS, STORE, cancel_prefetch_for, changes_after_fault, prefetch_is_done, wipe};
use crate::store_key;
use crate::sync::SpinMutex;

type Work = Pin<Box<dyn Future<Output = Result<Looked, String>> + Send>>;

/// What CranOS found in the store.
struct Looked {
    number: u64,
    key: Id,
    /// The number of changes of the index at the end of the look.
    changes: u64,
    /// The copies that still have no key of the password. `None`: a fault ended the work.
    open: Option<Vec<SnapshotStoreSlot>>,
    /// These copies are damaged. Their programs start new.
    damaged: Vec<SnapshotStoreSlot>,
}

/// The number of its store, and the work.
static WORK: SpinMutex<Option<(u64, Work)>> = SpinMutex::new(None);
static LOOKED: SpinMutex<Option<Looked>> = SpinMutex::new(None);

/// Ends the work. The old copies stay.
pub(super) fn stop() {
    drop(WORK.lock().take());
}

/// Copies that had no key can have one now.
pub(super) fn look_again() {
    stop();
    *LOOKED.lock() = None;
}

/// The number of the open store and the number of its changes.
fn store_now() -> Option<(u64, u64)> {
    STORE.lock().as_ref().map(|store| (store.number, store.changes))
}

/// The number of the store that needs this work.
fn due(key: Id) -> Option<u64> {
    let (number, changes) = store_now()?;
    let is_known = LOOKED.lock().as_ref().is_some_and(|looked| {
        close_work_is_known(
            looked.number,
            looked.key == key,
            looked.open.as_ref().is_some_and(Vec::is_empty),
            looked.changes,
            number,
            changes,
        )
    });
    (!is_known).then_some(number)
}

/// Asks for the copies that stay open. `None`: CranOS does not know them, or the computer has no password.
fn ask<T>(question: impl FnOnce(&Id, &[SnapshotStoreSlot]) -> T) -> Option<T> {
    let key = store_key::program_key()?;
    let (number, _) = store_now()?;
    let looked = LOOKED.lock();
    let looked = looked.as_ref().filter(|looked| (looked.number, looked.key) == (number, key))?;
    Some(question(&key, looked.open.as_ref()?))
}

/// The mark in the index after the end of this work. It changes with the main key and with the copies that stay
/// open, because their blocks become free later.
pub(super) fn mark() -> Option<u64> {
    ask(|key, open| {
        let mut text = String::with_capacity(96 + open.len() * 16);
        write_close_mark_text_into(
            &mut text,
            key,
            open.iter().map(|slot| (slot.offset, slot.generation)),
        );
        kept_memory::mark(&text)
    })
}

/// The number of copies that a person with the disk can read, although the computer has a password. `None`: CranOS
/// does not know it yet.
pub fn open_copies() -> Option<usize> {
    ask(|_, open| open.len())
}

/// The state of this work for Settings, one word and a sentence. `None`: the computer has no password or no store.
pub fn progress() -> Option<(&'static str, String)> {
    let key = store_key::program_key()?;
    store_now()?;
    Some(match open_copies() {
        // The next change of the store starts it again.
        None if due(key).is_none() => (
            "Not finished",
            "CranOS cannot encrypt the memory that it saved before the password, because the disk gave an error. It \
             tries again when the next program closes, and after the next start of the computer."
                .into(),
        ),
        None => ("Working", "CranOS encrypts the memory that it saved before the password.".into()),
        Some(0) if wipe::has_failed() => (
            "Not finished",
            "The memory of all closed programs is encrypted. CranOS cannot overwrite the old places of this memory, \
             because the disk gave an error. It tries again after the next start of the computer."
                .into(),
        ),
        Some(0) if wipe::is_due() => ("Working", "CranOS overwrites the old places of this memory.".into()),
        Some(0) => ("Encrypted", "The memory of all closed programs is encrypted.".into()),
        Some(open) => {
            let mut msg = String::new();
            write_close_open_copies_msg_into(&mut msg, open);
            ("Not encrypted", msg)
        }
    })
}

fn begin() -> Option<(u64, Work)> {
    let key = store_key::program_key()?;
    Some((due(key)?, Box::pin(close(key))))
}

/// Does one short step. Returns false when it has nothing to do. The wipe must not run between two steps, because
/// the new place of a copy still counts as free. No step runs while a program loads its memory. The program has the
/// disk for itself, and its place can be free since a moment.
pub(super) fn step() -> bool {
    let work = WORK.lock().take();
    let pause = !prefetch_is_done() || LOADS.load(Ordering::Acquire) > 0;
    if work.is_none() && pause {
        return false;
    }
    let Some((number, mut work)) = work.or_else(begin) else { return false };
    if pause {
        *WORK.lock() = Some((number, work));
        return true;
    }
    wipe::stop();
    match work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => *WORK.lock() = Some((number, work)),
        Poll::Ready(Ok(looked)) => {
            *LOOKED.lock() = Some(looked);
            wipe::look_again();
        }
        Poll::Ready(Err(error)) => {
            let Some(changes) = changes_after_fault(number) else { return true };
            crate::kprintln!("[vm-snapshot-store] a copy from before the password stays as it is: {error}");
            if let Some(key) = store_key::program_key() {
                *LOOKED.lock() = Some(Looked { number, key, changes, open: None, damaged: Vec::new() });
            }
        }
    }
    true
}

/// What happened to one copy.
enum End {
    /// It has a key of the password now.
    Closed,
    /// It left the store.
    Gone,
    /// It has no free place, or the disk did not give it. CranOS tries it again later.
    Stays,
    Damaged,
}

async fn close(key: Id) -> Result<Looked, String> {
    let mut out = Output::open().await?;
    super::closed::look(out.number).await;
    let damaged = LOOKED.lock().take().filter(|looked| looked.key == key);
    let mut damaged = damaged.map_or(Vec::new(), |looked| looked.damaged);
    let programs = out.store(|store| {
        let slots = store.index.slots.iter();
        slots.filter(|slot| !slot.app_key.starts_with("base:")).cloned().collect::<Vec<_>>()
    })?;
    let (mut open, mut closed) = (Vec::new(), 0);
    for slot in programs {
        let Some(start) = read(&mut out, slot.offset, sealed::PREFIX).await? else {
            open.push(slot);
            continue;
        };
        let is_old = match sealed::key_id(&start) {
            // Without its key nobody reads this copy, and CranOS cannot either.
            Some(id) => id != key && store_key::find(&id) == Found::Key(()),
            None => has_disk_magic(&start),
        };
        if !is_old {
            continue;
        }
        let end = if damaged.contains(&slot) { End::Damaged } else { move_copy(&mut out, &slot, start).await? };
        match end {
            End::Closed => closed += 1,
            End::Gone => {}
            // CranOS makes a prepared program again.
            End::Stays if out.store(|store| store.index.is_prepared(&slot.app_key))? => {
                cancel_prefetch_for(|key| key == slot.app_key);
                out.change_index(|store| store.index.slots.contains(&slot) && store.index.remove(&slot.app_key)).await?;
            }
            End::Stays => open.push(slot),
            End::Damaged => {
                open.push(slot.clone());
                damaged.retain(|old| *old != slot);
                damaged.push(slot);
            }
        }
    }
    if closed + open.len() > 0 {
        crate::kprintln!(
            "[vm-snapshot-store] {closed} copies from before the password got its key, {} stay open",
            open.len()
        );
    }
    let changes = out.store(|store| store.changes)?;
    Ok(Looked { number: out.number, key, changes, open: Some(open), damaged })
}

/// `None`: the disk does not give this place.
async fn read(out: &mut Output, at: u64, len: usize) -> Result<Option<Vec<u8>>, String> {
    let bytes = out.read(at, len).await;
    out.store(|_| ())?;
    Ok(bytes.ok())
}

async fn move_copy(out: &mut Output, slot: &SnapshotStoreSlot, start: Vec<u8>) -> Result<End, String> {
    let name = &slot.app_key;
    let Some(len) = header_len(&start) else { return Ok(End::Damaged) };
    let head = if len > start.len() { read(out, slot.offset, len).await? } else { Some(start) };
    let Some(head) = head else { return Ok(End::Stays) };
    let Ok(old) = Header::open(name, &head) else { return Ok(End::Damaged) };
    let save = store_key::new_save(Kind::Programs).await?.ok_or("the computer has no password now")?;
    let about = encode_manifest(&old.manifest)?;
    let (_, places, byte_len) = sealed::places(about.len(), old.chunks.iter().map(|chunk| chunk.1));
    let is_there = |out: &Output| out.store(|store| store.index.slots.contains(slot));
    let place = out.change_index(|store| store.index.place_beside(store.capacity, byte_len, name)).await?;
    let Some(place) = place else { return Ok(End::Stays) };
    let mut blocks = Vec::with_capacity(places.len());
    let mut unsafe_bytes = 0;
    for (number, (&(from, len, sha256), &to)) in old.chunks.iter().zip(&places).enumerate() {
        // The program can use up its copy at any time.
        if !is_there(out)? {
            return Ok(End::Gone);
        }
        let Some(mut chunk) = read(out, slot.offset + from, len as usize).await? else { return Ok(End::Stays) };
        let (mut was, mut is) = (Sha256::new(), Sha256::new());
        for (i, part) in chunk.chunks_mut(BLOCK).enumerate() {
            was.update(&*part);
            if let Some(key) = &old.key {
                key.crypt(number as u64, i * BLOCK, part);
            }
            save.key().crypt(number as u64, i * BLOCK, part);
            is.update(&*part);
            checkpoint().await;
        }
        if was.finalize()[..] != sha256 {
            return Ok(End::Damaged);
        }
        blocks.push(Block { len, sha256: is.finalize().into() });
        for (i, piece) in chunk.chunks(PIECE).enumerate() {
            out.write(place + to + (i * PIECE) as u64, piece).await?;
        }
        unsafe_bytes += chunk.len();
        if unsafe_bytes >= FLUSH_BYTES {
            out.flush().await?;
            unsafe_bytes = 0;
        }
    }
    for (i, piece) in save.finish(name, &about, &blocks)?.chunks(PIECE).enumerate() {
        out.write(place + (i * PIECE) as u64, piece).await?;
    }
    out.flush().await?;
    // A preparation would read the old place.
    cancel_prefetch_for(|key| key == name);
    Ok(match out.change_index(|store| store.index.move_copy(slot, place, byte_len)).await? {
        true => End::Closed,
        false => End::Gone,
    })
}
