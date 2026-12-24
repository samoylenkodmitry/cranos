//! Writes the memory of closed programs into the store. The desktop core does it in short steps.
//!
//! Every index on the disk stays true, also when the power fails between two writes:
//! 1. The old entry of the program leaves the index, and also the entries in the way. Flush.
//! 2. The packed chunks go to the free place, then the header with their hashes. Flush.
//! 3. The new entry goes into the index. Flush.
//!
//! No index names the new chunks before step 3. A failure ends the job, and the copy in the RAM stays.
//! A cancelled job can leave one command in the drive. The driver ends it before the next command, so an
//! old write never lands on a newer copy.

use super::pack::Chunks;
use super::{
    NEVER, NEXT_PROBE, STORE, STORE_COMES, STORE_FILE_PATH, StoreBacking, cancel_prefetch_for,
    ensure_store_open, run, wipe, write_index,
};
use crate::cpu::now_nanos;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::{self, LiveVmSnapshot};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::checkpoint;
use cranos_runtime::vm_snapshot::{SnapshotManifest, SnapshotStoreSlot, encode_packed_header};

/// One step gives this many bytes to the disk. This takes less than a millisecond.
const PIECE: usize = 512 * 1024;
/// A flush of some GiB can take longer than the limit of a flush. A flush after so many bytes stays short.
const FLUSH_BYTES: usize = 256 << 20;
/// The store can open late, for example when the storage service must start first.
const OPEN_LIMIT_NS: u64 = 30_000_000_000;
/// The expected time for 1 MiB before the first measurement.
const NS_PER_MIB: u64 = 1_000_000;

/// The memory of a closed program and what the index says about it.
pub struct Copy {
    pub snap: Arc<LiveVmSnapshot>,
    pub key: String,
    pub image_size: u64,
    pub home_write_seq: u64,
    /// No person used the program yet. Its copy takes no place of another program.
    pub prepared: bool,
}

/// A copy that is not on the disk yet.
pub struct Saving {
    pub label: String,
    pub done_mib: u64,
    pub total_mib: u64,
}

struct Job {
    key: String,
    prepared: bool,
    total_mib: u64,
    work: Pin<Box<dyn Future<Output = Result<(), String>> + Send>>,
}


/// The first job runs. The other ones wait.
static JOBS: SpinMutex<VecDeque<Job>> = SpinMutex::new(VecDeque::new());
/// The jobs of these copies failed. The disk can still have an older copy of the same program.
static FAILED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
/// Removed entries that are not on the disk yet.
static REMOVALS: SpinMutex<Vec<Pin<Box<dyn Future<Output = bool> + Send>>>> = SpinMutex::new(Vec::new());
static BEGAN_NS: AtomicU64 = AtomicU64::new(0);
static DONE_MIB: AtomicU64 = AtomicU64::new(0);

/// Queues a copy. It replaces an older copy of the same program.
pub fn start(copy: Copy) {
    cancel(&copy.key);
    cancel_prefetch_for(|key| key == copy.key);
    if !wipe::allows(&copy.key) {
        return;
    }
    JOBS.lock().push_back(Job {
        key: copy.key.clone(),
        prepared: copy.prepared,
        total_mib: copy.snap.chunk_frames.len() as u64 * 2,
        work: Box::pin(write(copy)),
    });
}

/// Runs the work that takes entries out of the index. It does not wait for the copies.
pub(super) fn remove_later(work: impl Future<Output = bool> + Send + 'static) {
    REMOVALS.lock().push(Box::pin(work));
}

/// Does one short step. Returns false when nothing waits.
pub fn step() -> bool {
    // A removal of an old copy comes before a new copy of the same program.
    let mut removals = core::mem::take(&mut *REMOVALS.lock());
    removals.retain_mut(|work| work.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    let removing = !removals.is_empty();
    REMOVALS.lock().splice(0..0, removals);
    let creating = super::create::step() | removing;
    // A poll can reach the other functions of this file, so it runs without the lock.
    let next = JOBS.lock().pop_front();
    let Some(mut job) = next else {
        if super::create::is_ending() {
            wipe::stop();
            return creating;
        }
        return wipe::step() | creating;
    };
    // The copy can take a block that gets zeros now.
    wipe::stop();
    match job.work.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => JOBS.lock().push_front(job),
        Poll::Ready(Ok(())) => {}
        Poll::Ready(Err(error)) => {
            crate::kprintln!("[vm-snapshot-store] persist '{}' skipped: {error}", job.key);
            FAILED.lock().push(job.key);
        }
    }
    true
}

/// Lists the copies that a restart would lose now. The first one is on its way to the disk.
pub fn busy() -> Vec<Saving> {
    let mut done = DONE_MIB.load(Ordering::Relaxed);
    let jobs = JOBS.lock();
    let mut list: Vec<Saving> = jobs
        .iter()
        .map(|job| Saving {
            label: vm_snapshot_host::program_label(&job.key).unwrap_or_else(|| job.key.clone()),
            done_mib: core::mem::take(&mut done).min(job.total_mib),
            total_mib: job.total_mib,
        })
        .collect();
    if list.is_empty() && super::create::is_running() {
        let (done_mib, total_mib) = super::create::progress_mib().unwrap_or((0, 0));
        list.push(Saving {
            label: String::from("Saved program memory"),
            done_mib,
            total_mib,
        });
    }
    list
}

/// Returns the expected time until the copy of `key` is on the disk. `None`: no job has this copy.
pub fn time_left_ns(key: &str) -> Option<u64> {
    let done = DONE_MIB.load(Ordering::Relaxed);
    let rate = match done {
        0..64 => NS_PER_MIB,
        _ => now_nanos().saturating_sub(BEGAN_NS.load(Ordering::Relaxed)) / done,
    };
    let jobs = JOBS.lock();
    let position = jobs.iter().position(|job| job.key == key)?;
    let total: u64 = jobs.iter().take(position + 1).map(|job| job.total_mib).sum();
    Some(total.saturating_sub(done) * rate)
}

/// Returns true when the newest copy of `key` is on the disk.
pub fn is_saved(key: &str) -> bool {
    time_left_ns(key).is_none() && !FAILED.lock().iter().any(|failed| failed == key) && super::has_slot(key)
}

/// Ends the job of `key`. The caller deletes the copy or has a newer one.
pub fn cancel(key: &str) {
    FAILED.lock().retain(|failed| failed != key);
    let mut jobs = JOBS.lock();
    if jobs.front().is_some_and(|job| job.key == key) {
        DONE_MIB.store(0, Ordering::Relaxed);
    }
    jobs.retain(|job| job.key != key);
}

/// Like [`cancel`] for all copies with such a name.
pub(super) fn cancel_all(ends: impl Fn(&str) -> bool) {
    let keys: Vec<String> = JOBS.lock().iter().map(|job| job.key.clone()).filter(|key| ends(key)).collect();
    keys.iter().for_each(|key| cancel(key));
}

/// Ends the jobs of prepared programs. A restart does not wait for them.
pub fn cancel_prepared() {
    let prepared: Vec<_> = JOBS.lock().iter().filter(|job| job.prepared).map(|job| job.key.clone()).collect();
    prepared.iter().for_each(|key| cancel(key));
}

/// Returns true while a copy or a removal can still reach the disk. The last eject before a restart waits for it.
/// Nobody starts the storage service at that time, so a store that waits for a new one never opens.
pub fn holds_eject(service_runs: bool) -> bool {
    let waits = !JOBS.lock().is_empty() || !REMOVALS.lock().is_empty();
    crate::prepare::is_running()
        || (waits && (service_runs || !STORE_COMES.load(Ordering::Acquire)))
        || (service_runs && super::create::is_running())
}

/// Ends all jobs. These programs start fresh after a restart.
pub fn abandon() {
    DONE_MIB.store(0, Ordering::Relaxed);
    JOBS.lock().clear();
    REMOVALS.lock().clear();
    wipe::stop();
    super::create::abandon();
}

fn header(manifest: &SnapshotManifest, stored: &[u32]) -> Result<(Vec<u8>, Vec<u64>), String> {
    encode_packed_header(manifest, stored).map_err(|e| format!("encode CRANDSK3 header: {e}"))
}

async fn write(copy: Copy) -> Result<(), String> {
    let Copy { snap, key, image_size, home_write_seq, prepared } = copy;
    let began = now_nanos();
    BEGAN_NS.store(began, Ordering::Relaxed);
    DONE_MIB.store(0, Ordering::Relaxed);
    if key.is_empty() || key.len() > 128 {
        return Err("invalid name".to_string());
    }
    let mut out = Output::open().await?;
    let mut manifest = snap.manifest.clone();
    // The place on the disk needs the size. So all chunks are packed twice, and no copy of them fills the RAM.
    let mut stored = Vec::with_capacity(manifest.chunks.len());
    let mut chunks = Chunks::new(&snap, true);
    while let Some(packed) = chunks.next().await {
        stored.push(packed.len);
        DONE_MIB.fetch_add(1, Ordering::Relaxed);
    }
    // The hashes come later. They do not change the size of the header.
    let (header_bytes, offsets) = header(&manifest, &stored)?;
    let byte_len =
        offsets.last().zip(stored.last()).map_or(header_bytes.len() as u64, |(&at, &len)| at + u64::from(len));
    if offsets.len() != snap.chunk_frames.len() {
        return Err("snapshot chunk count mismatch".to_string());
    }

    // The new copy can need the place of another one. A program that starts now may still read it.
    // Such a start ends before the last eject.
    while super::LOADS.load(Ordering::Acquire) > 0 {
        checkpoint().await;
    }
    let version = manifest.platform.as_ref().map_or(0, |platform| platform.image.version());
    let (place, removed) = if prepared {
        let place = out.change_index(|store| {
            store.index.make_room_for_prepared(store.capacity, byte_len, &key, version)
        });
        let Some(place) = place.await? else {
            super::change_note(&key, |note| (note.version, note.mib) = (version, byte_len.div_ceil(1 << 20) as u32));
            return Err("no free place for a prepared program".to_string());
        };
        place
    } else {
        let place = out.change_index(|store| {
            // Nobody misses a prepared program.
            let quiet: Vec<_> = store.index.notes.iter().filter(|n| n.prepared).map(|n| n.key.clone()).collect();
            let (place, mut removed) = store.index.make_room(store.capacity, byte_len, &key)?;
            removed.retain(|key| !quiet.contains(key));
            Some((place, removed))
        });
        place.await?.ok_or_else(|| format!("{STORE_FILE_PATH} is too small for {} MiB", byte_len >> 20))?
    };
    if !prepared {
        removed.iter().for_each(|key| vm_snapshot_host::tell_removed(key));
    }

    let mut chunks = Chunks::new(&snap, false);
    let mut unsafe_bytes = 0;
    for ((chunk, &len), &offset) in manifest.chunks.iter_mut().zip(&stored).zip(&offsets) {
        let Some(packed) = chunks.next().await.filter(|packed| packed.len == len) else {
            return Err("the memory of the copy changed".to_string());
        };
        let data = packed.bytes.as_deref().unwrap_or_else(|| chunks.raw());
        for (i, piece) in data.chunks(PIECE).enumerate() {
            out.write(place + offset + (i * PIECE) as u64, piece).await?;
        }
        chunk.sha256 = packed.sha256;
        DONE_MIB.fetch_add(1, Ordering::Relaxed);
        unsafe_bytes += data.len();
        if unsafe_bytes >= FLUSH_BYTES {
            unsafe_bytes = 0;
            out.flush().await?;
        }
    }
    out.write(place, &header(&manifest, &stored)?.0).await?;
    out.flush().await?;

    let entry = SnapshotStoreSlot {
        app_key: key.clone(),
        offset: place,
        byte_len,
        image_size,
        home_write_seq,
        generation: 0,
        mem_mib: manifest.mem_mib,
        chunk_count: manifest.chunks.len() as u32,
        vcpu_count: manifest.vcpus.len() as u8,
    };
    let named = out.change_index(|store| store.index.add_copy(entry, version, prepared)).await;
    if named.is_err() {
        // The drive can lose this entry. The next change of the index removes it for sure.
        out.store(|store| store.remove(&key))?;
    }
    named?;
    crate::kprintln!(
        "[vm-snapshot-store] persisted '{key}' ({} MiB for {} chunks, vcpus={}, home_seq={home_write_seq}) in {} us",
        byte_len >> 20,
        manifest.chunks.len(),
        manifest.vcpus.len(),
        now_nanos().saturating_sub(began) / 1_000,
    );
    Ok(())
}

/// The open store of one job. It ends when the store opens again, because the index can be another one.
pub(super) struct Output {
    pub(super) number: u64,
    disk: nvme::OpenDisk,
}

impl Output {
    pub(super) async fn open() -> Result<Self, String> {
        let mut limit = now_nanos() + OPEN_LIMIT_NS;
        loop {
            if let Some(store) = ensure_store_open(&mut STORE.lock()) {
                return Ok(Self { number: store.number, disk: store.disk });
            }
            if super::create::is_running() {
                limit = now_nanos() + OPEN_LIMIT_NS;
                checkpoint().await;
                continue;
            }
            if NEXT_PROBE.load(Ordering::Acquire) == NEVER {
                if super::NO_FILE.load(Ordering::Acquire) && super::create::start() {
                    limit = now_nanos() + OPEN_LIMIT_NS;
                    checkpoint().await;
                    continue;
                }
                return Err(super::create::unavailable_reason()
                    .unwrap_or_else(|| format!("{STORE_FILE_PATH} unavailable")));
            }
            if now_nanos() >= limit {
                return Err(format!("{STORE_FILE_PATH} unavailable"));
            }
            checkpoint().await;
        }
    }

    pub(super) fn store<T>(&self, act: impl FnOnce(&mut StoreBacking) -> T) -> Result<T, String> {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == self.number);
        store.map(act).ok_or_else(|| format!("{STORE_FILE_PATH} opened again"))
    }

    /// Changes the index and waits until the change is on the disk.
    pub(super) async fn change_index<T>(&self, change: impl FnOnce(&mut StoreBacking) -> T) -> Result<T, String> {
        let value = self.store(|store| {
            store.changes += 1;
            change(store)
        })?;
        write_index(self.number).await.map_err(|error| format!("write CRANIDX1 bank: {error}"))?;
        Ok(value)
    }

    pub(super) async fn write(&mut self, at: u64, data: &[u8]) -> Result<(), String> {
        let ranges = self
            .store(|store| store.translate_slices(at, data.len()))?
            .ok_or("snapshot store write out of extent bounds")?;
        self.command(nvme::Job::write(self.disk, ranges, data.to_vec())).await
    }

    pub(super) async fn flush(&mut self) -> Result<(), String> {
        self.command(nvme::Job::flush(self.disk)).await
    }

    async fn command(&mut self, job: nvme::Job) -> Result<(), String> {
        let (disk, result) = run(job).await;
        self.disk = disk;
        // The drive takes one command at a time. In this pass the running programs can use it.
        checkpoint().await;
        result.map(drop).map_err(|error| format!("write CRANDSK3: {error}"))
    }
}
