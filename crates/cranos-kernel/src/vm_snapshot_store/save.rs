//! Writes the memory of closed programs into the store. The desktop core does it in short steps.
//!
//! Every index on the disk stays true, also when the power fails between two writes:
//! 1. The old entry of a program leaves the index. A free place that holds the unpacked copy needs no more.
//!    Without such a place all chunks are packed one time for their size, and the entries in the way leave
//!    too. The older copy of a started system leaves only when the store has no place for both. Flush.
//! 2. The packed chunks go to the free place. Flush. Then the header with their hashes. Flush.
//! 3. The new entry goes into the index. The older copy of a started system leaves it in the same step. Flush.
//!
//! A started system can hold the sign-in of a person, so its copy is encrypted, see [`cranos_runtime::sealed`].
//! On a computer with a password the copies of programs are encrypted too. The common Linux holds nothing of a
//! person and starts programs before the unlock, so it stays open. Each job takes a new key at its start and
//! encrypts each chunk once.
//!
//! No index names the new chunks before step 3. A failure ends the job, and the copy in the RAM stays.
//! A cancelled job can leave commands in the drive. An old write never lands on a newer copy or on the zeros
//! of a wipe:
//! - The first queue ends its old command before the next one. Each job changes the index there before its
//!   chunks go to the second queue.
//! - The second queue takes no write before the end of a write without a user. [`Output::write`] waits for
//!   it too.

use super::pack::{Chunks, Memory, Packed};
use super::{
    NEVER, NEXT_PROBE, STEP_NS, STORE, STORE_COMES, STORE_FILE_PATH, StoreBacking,
    cancel_prefetch_for, close, ensure_store_open, run, wipe, write_index,
};
use crate::chunk_writer::ChunkWriter;
use crate::cpu::now_nanos;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::{self, LiveVmSnapshot};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::checkpoint;
use cranos_runtime::kernel_audio_acpi_native_hotpath::StackPreparedKeys;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    estimate_snapshot_save_remaining_ns, next_snapshot_chunk_offset, write_prefixed_err_into,
    write_snapshot_mib_err_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    InlineList, open_packed_snapshot_span, open_packed_snapshot_span_blocks,
    open_packed_snapshot_span_uniform, sealed_snapshot_span_blocks, sealed_snapshot_span_lens,
    sealed_snapshot_span_uniform,
};
use cranos_runtime::linux_base;
use cranos_runtime::packed_chunk::{CHUNK, pack_cache_budget_bytes};
use cranos_runtime::sealed::{self, Block};
use cranos_runtime::session_end::Hold;
use cranos_runtime::store_keys::Kind;
use cranos_runtime::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, SnapshotManifest, SnapshotStoreIndex, SnapshotStoreSlot, encode_manifest,
    encode_packed_header,
};

pub(super) const PIECE: usize = 512 * 1024;
pub(super) const FLUSH_BYTES: usize = 256 << 20;
const OPEN_LIMIT_NS: u64 = 30_000_000_000;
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

/// A started system. CranOS can make it again, so it takes no place of a person.
pub struct System {
    pub memory: Arc<dyn Memory>,
    pub key: &'static str,
    pub label: &'static str,
    /// What the next start of CranOS must know about this copy. It is encrypted like the memory.
    pub about: Vec<u8>,
    pub mem_mib: u32,
    pub vcpus: u8,
    /// It takes no place of another copy.
    pub only_free: bool,
    /// A restart waits for it.
    pub ends_first: bool,
}

/// A copy that is not on the disk yet.
pub struct Saving {
    pub label: String,
    pub done_mib: u64,
    pub total_mib: u64,
}

struct Job {
    key: String,
    label: Option<&'static str>,
    prepared: bool,
    total_mib: u64,
    work: Pin<Box<dyn Future<Output = Result<(), String>> + Send>>,
}

static JOBS: SpinMutex<VecDeque<Job>> = SpinMutex::new(VecDeque::new());
static FAILED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
static REMOVALS: SpinMutex<Vec<Pin<Box<dyn Future<Output = bool> + Send>>>> =
    SpinMutex::new(Vec::new());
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
        label: None,
        prepared: copy.prepared,
        total_mib: copy.snap.chunk_frames.len() as u64 * 2,
        work: Box::pin(write(Source::program(copy))),
    });
}

/// Queues the copy of a started system. It replaces the older copy of this system.
pub fn start_system(system: System) {
    cancel(system.key);
    if !wipe::allows(system.key) {
        return;
    }
    JOBS.lock().push_back(Job {
        key: system.key.into(),
        label: Some(system.label),
        prepared: !system.ends_first,
        total_mib: system.memory.chunks() as u64 * 2,
        work: Box::pin(write(Source::system(system))),
    });
}

pub(super) fn remove_later(work: impl Future<Output = bool> + Send + 'static) {
    REMOVALS.lock().push(Box::pin(work));
}

/// Does one short step. Returns false when nothing waits.
pub fn step() -> bool {
    // All other work waits for the store that the growth closed.
    if super::grow::is_away() {
        return super::grow::step();
    }
    // A removal of an old copy comes before a new copy of the same program.
    let mut removals = {
        let mut guard = REMOVALS.lock();
        if guard.is_empty() {
            Vec::new()
        } else {
            core::mem::take(&mut *guard)
        }
    };
    let removing = if removals.is_empty() {
        false
    } else {
        removals.retain_mut(|work| {
            work.as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        });
        if !removals.is_empty() {
            REMOVALS.lock().splice(0..0, removals);
            true
        } else {
            false
        }
    };
    if removing {
        // These works get no step during a removal, because zeros must not land on a copy that the disk still names.
        // Such a work can have the turn for the index, and the removal needs it.
        close::stop();
        wipe::stop();
    }
    let creating = super::create::step() | removing;
    // A poll can reach the other functions of this file, so it runs without the lock.
    let next = JOBS.lock().pop_front();
    let Some(mut job) = next else {
        // A cancelled job can leave work without a processor for it. This work still holds the memory.
        crate::spare_work::help(now_nanos() + super::STEP_NS);
        if super::create::is_ending() {
            close::stop();
            return creating || wipe::step(true);
        }
        super::find_lost();
        // The store closes for the growth and then forgets the heads of removed copies, so this work comes last.
        return creating
            || super::closed::step()
            || close::step()
            || wipe::step(false)
            || super::grow::step();
    };
    // The copy can take a block that gets zeros or an older copy now.
    close::stop();
    wipe::stop();
    match job
        .work
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Pending => JOBS.lock().push_front(job),
        Poll::Ready(Ok(())) => {}
        Poll::Ready(Err(error)) => {
            crate::kprintln!("[vm-snapshot-store] persist '{}' skipped: {error}", job.key);
            FAILED.lock().push(job.key);
        }
    }
    true
}

fn copies() -> Vec<Saving> {
    let mut done = DONE_MIB.load(Ordering::Relaxed);
    let jobs = JOBS.lock();
    let mut out = Vec::with_capacity(jobs.len());
    for job in jobs.iter() {
        out.push(Saving {
            label: job
                .label
                .map(String::from)
                .or_else(|| vm_snapshot_host::program_label(&job.key))
                .unwrap_or_else(|| job.key.clone()),
            done_mib: core::mem::take(&mut done).min(job.total_mib),
            total_mib: job.total_mib,
        });
    }
    out
}

/// Lists the copies that a restart would lose now.
pub fn busy() -> Vec<Saving> {
    let mut list = copies();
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
    let elapsed_ns = now_nanos().saturating_sub(BEGAN_NS.load(Ordering::Relaxed));
    let jobs = JOBS.lock();
    let position = jobs.iter().position(|job| job.key == key)?;
    let total: u64 = jobs
        .iter()
        .take(position + 1)
        .map(|job| job.total_mib)
        .sum();
    Some(estimate_snapshot_save_remaining_ns(
        done, total, elapsed_ns, NS_PER_MIB,
    ))
}

/// Returns true when the newest copy of `key` is on the disk.
pub fn is_saved(key: &str) -> bool {
    time_left_ns(key).is_none()
        && !FAILED.lock().iter().any(|failed| failed == key)
        && super::has_slot(key)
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

pub(super) fn cancel_all(ends: impl Fn(&str) -> bool) {
    let mut cancelled_keys: InlineList<String, 8> = InlineList::new();
    {
        let mut jobs = JOBS.lock();
        if jobs.front().is_some_and(|job| ends(&job.key)) {
            DONE_MIB.store(0, Ordering::Relaxed);
        }
        let mut i = 0usize;
        while i < jobs.len() {
            if ends(&jobs[i].key) {
                if let Some(job) = jobs.remove(i) {
                    cancelled_keys.push(job.key);
                }
            } else {
                i += 1;
            }
        }
    }
    if !cancelled_keys.is_empty() {
        FAILED
            .lock()
            .retain(|failed| !cancelled_keys.any(|k| k == failed));
    }
}

/// Ends the jobs of prepared programs. A restart does not wait for them.
pub fn cancel_prepared() {
    let mut cancelled_keys: InlineList<String, 8> = InlineList::new();
    {
        let mut jobs = JOBS.lock();
        if !jobs.iter().any(|job| job.prepared) {
            return;
        }
        if jobs.front().is_some_and(|job| job.prepared) {
            DONE_MIB.store(0, Ordering::Relaxed);
        }
        let mut i = 0usize;
        while i < jobs.len() {
            if jobs[i].prepared {
                if let Some(job) = jobs.remove(i) {
                    cancelled_keys.push(job.key);
                }
            } else {
                i += 1;
            }
        }
    }
    if !cancelled_keys.is_empty() {
        FAILED
            .lock()
            .retain(|failed| !cancelled_keys.any(|k| k == failed));
    }
}

/// The last eject before a restart waits for these works. [`step`] and [`crate::prepare::poll`] bring each one to its
/// end. Nobody starts the storage service at that time, so a store that waits for a new one never opens.
pub fn holds(service_runs: bool) -> Vec<Hold> {
    let mut holds = Vec::new();
    if service_runs || !STORE_COMES.load(Ordering::Acquire) {
        holds.extend(copies().into_iter().map(|copy| Hold::Copy(copy.label)));
        holds.extend((!REMOVALS.lock().is_empty()).then_some(Hold::List));
        holds.extend(wipe::has_heads().then_some(Hold::OldMemory));
    }
    holds.extend(
        (service_runs && (super::create::is_running() || super::grow::is_away()))
            .then_some(Hold::File),
    );
    holds.extend(crate::prepare::is_running().then_some(Hold::Prepared));
    holds
}

/// Ends all jobs. These programs start fresh after a restart.
pub fn abandon() {
    DONE_MIB.store(0, Ordering::Relaxed);
    JOBS.lock().clear();
    REMOVALS.lock().clear();
    close::stop();
    wipe::stop();
    wipe::leave_heads();
    super::create::abandon();
    super::grow::abandon();
}

fn prefixed_err(prefix: &str, err: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + err.len());
    write_prefixed_err_into(&mut out, prefix, err);
    out
}

fn failed(error: &'static str) -> String {
    prefixed_err("write CRANDSK3: ", error)
}

enum About {
    Program(Box<SnapshotManifest>),
    System(Vec<u8>),
}

enum Head {
    Open(Box<SnapshotManifest>),
    Sealed(sealed::Save, Vec<u8>),
}

impl Head {
    async fn new(key: &str, about: About) -> Result<Self, &'static str> {
        Ok(match about {
            About::System(about) => Self::Sealed(
                crate::store_key::new_save(Kind::Systems)
                    .await?
                    .ok_or("it has no key")?,
                about,
            ),
            About::Program(manifest) if key == linux_base::KEY => Self::Open(manifest),
            About::Program(manifest) => match crate::store_key::new_save(Kind::Programs).await? {
                Some(save) => Self::Sealed(save, encode_manifest(&manifest)?),
                None => Self::Open(manifest),
            },
        })
    }

    fn span_uniform(&self, count: usize, uniform_len: u32) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span_uniform(manifest, count, uniform_len)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_uniform(about.len(), count, uniform_len).map_err(String::from)
            }
        }
    }

    fn span_lens(&self, stored: &[u32]) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span(manifest, stored)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_lens(about.len(), stored).map_err(String::from)
            }
        }
    }

    fn span_blocks(&self, blocks: &[Block]) -> Result<(u64, u64), String> {
        match self {
            Self::Open(manifest) => open_packed_snapshot_span_blocks(manifest, blocks)
                .map_err(|e| prefixed_err("encode CRANDSK3 header: ", e)),
            Self::Sealed(_, about) => {
                sealed_snapshot_span_blocks(about.len(), blocks).map_err(String::from)
            }
        }
    }

    fn finish(self, key: &str, blocks: &[Block]) -> Result<Vec<u8>, String> {
        match self {
            Self::Open(mut manifest) => {
                let mut stored = Vec::with_capacity(blocks.len());
                for (chunk, block) in manifest.chunks.iter_mut().zip(blocks) {
                    chunk.sha256 = block.sha256;
                    stored.push(block.len);
                }
                Ok(header(&manifest, &stored)?.0)
            }
            Self::Sealed(save, about) => save.finish(key, &about, blocks).map_err(String::from),
        }
    }
}

fn header(manifest: &SnapshotManifest, stored: &[u32]) -> Result<(Vec<u8>, Vec<u64>), String> {
    encode_packed_header(manifest, stored).map_err(|e| prefixed_err("encode CRANDSK3 header: ", e))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rank {
    Person,
    Prepared,
    System,
}

struct Source {
    memory: Arc<dyn Memory>,
    about: About,
    rank: Rank,
    only_free: bool,
    version: u64,
    entry: SnapshotStoreSlot,
}

impl Source {
    fn program(copy: Copy) -> Self {
        let Copy {
            snap,
            key,
            image_size,
            home_write_seq,
            prepared,
        } = copy;
        let manifest = snap.manifest.clone();
        Self {
            rank: if prepared {
                Rank::Prepared
            } else {
                Rank::Person
            },
            only_free: false,
            version: manifest
                .platform
                .as_ref()
                .map_or(0, |platform| platform.image.version()),
            entry: SnapshotStoreSlot {
                app_key: key,
                image_size,
                home_write_seq,
                mem_mib: manifest.mem_mib,
                chunk_count: manifest.chunks.len() as u32,
                vcpu_count: manifest.vcpus.len() as u8,
                ..SnapshotStoreSlot::default()
            },
            about: About::Program(Box::new(manifest)),
            memory: snap,
        }
    }

    fn system(system: System) -> Self {
        let System {
            memory,
            key,
            about,
            mem_mib,
            vcpus,
            only_free,
            ..
        } = system;
        Self {
            rank: Rank::System,
            only_free,
            version: 0,
            entry: SnapshotStoreSlot {
                app_key: key.into(),
                mem_mib,
                chunk_count: memory.chunks() as u32,
                vcpu_count: vcpus,
                ..SnapshotStoreSlot::default()
            },
            about: About::System(about),
            memory,
        }
    }
}

async fn write(source: Source) -> Result<(), String> {
    let Source {
        memory,
        about,
        rank,
        only_free,
        version,
        entry,
    } = source;
    let key = entry.app_key.clone();
    let began = now_nanos();
    BEGAN_NS.store(began, Ordering::Relaxed);
    DONE_MIB.store(0, Ordering::Relaxed);
    if key.is_empty() || key.len() > 128 {
        return Err(String::from("invalid name"));
    }
    let head = Head::new(&key, about).await?;
    let mut out = Output::open().await?;
    super::closed::look(out.number).await;
    if out.store(|store| store.index.is_held(&key))? {
        return Err(String::from(
            "the disk has an older memory of this program, and this computer has no key for it",
        ));
    }
    // The new copy can need the place of another one. A program that starts now may still read it.
    // Such a start ends before the last eject.
    let loads_end = async || {
        while super::LOADS.load(Ordering::Acquire) > 0 {
            checkpoint().await;
        }
    };
    loads_end().await;
    let count = memory.chunks();
    let (first, most_bytes) = head.span_uniform(count, CHUNK as u32)?;
    let is_system = rank == Rank::System;
    let evict_prepared = !only_free && rank != Rank::Prepared;
    let find = |index: &mut SnapshotStoreIndex, capacity: u64| {
        // The memory of a person stays when a prepared program has the same version.
        let is_refused =
            rank == Rank::Prepared && index.has_version(&key, version) && !index.is_prepared(&key);
        if is_refused {
            return None;
        }
        let mut ignored_prepared = Vec::new();
        index.single_pass_place_into(
            capacity,
            most_bytes,
            &key,
            is_system,
            evict_prepared,
            &mut ignored_prepared,
        )
    };
    let mut place = None;
    let can_single_pass = out.store(|store| {
        let is_refused = rank == Rank::Prepared
            && store.index.has_version(&key, version)
            && !store.index.is_prepared(&key);
        !is_refused
            && store.index.can_single_pass_place(
                store.capacity,
                most_bytes,
                &key,
                is_system,
                evict_prepared,
            )
    })?;
    if can_single_pass {
        place = out
            .change_index(|store| find(&mut store.index, store.capacity))
            .await?;
    }
    let has_older = is_system && super::has_slot(&key);
    let mut size_ms = 0;
    let mut cached_chunks = None;
    // A chunk has 2 MiB. Each pass over it counts as a half.
    let (place, room, mib) = match place {
        Some(place) => (place, most_bytes, 2),
        None if only_free => return Err(String::from("no free place")),
        None => {
            let began = now_nanos();
            let cache_budget = pack_cache_budget_bytes(crate::mem::heap_free_bytes());
            let mut stored = Vec::with_capacity(count);
            let mut measured = Vec::with_capacity(count);
            let mut chunks = Chunks::measure(&memory, cache_budget);
            while let Some(chunk) = chunks.next_measured().await {
                stored.push(chunk.len());
                measured.push(Some(chunk));
                DONE_MIB.fetch_add(1, Ordering::Relaxed);
            }
            size_ms = now_nanos().saturating_sub(began) / 1_000_000;
            loads_end().await;
            let byte_len = head.span_lens(&stored)?.1;
            let place = make_room(&out, rank, &key, version, byte_len).await?;
            cached_chunks = Some(measured);
            (place, byte_len, 1)
        }
    };

    if has_older {
        if super::has_slot(&key) {
            crate::kprintln!(
                "[vm-snapshot-store] the older copy of '{key}' stays until the new one is complete"
            );
        } else {
            crate::kprintln!(
                "[vm-snapshot-store] the older copy of '{key}' left first, because the store has no place for both"
            );
        }
    }

    let save_key = match &head {
        Head::Sealed(save, _) => Some(save.key().clone()),
        Head::Open(_) => None,
    };
    let mut chunks = match cached_chunks {
        Some(measured) => Chunks::from_measured(&memory, save_key, measured),
        None => Chunks::new(&memory, save_key),
    };
    let mut blocks = Vec::with_capacity(count);
    let mut writer = ChunkWriter::<Packed>::new(out.disk).map_err(failed)?;
    let mut unsafe_bytes = 0;
    let mut at = first;
    loop {
        while unsafe_bytes < FLUSH_BYTES
            && writer.wants_more()
            && let Some(packed) = chunks.take()
        {
            let (len, sha256) = (packed.len, packed.sha256);
            if at + u64::from(len) > room {
                return Err(String::from("the memory of the copy changed"));
            }
            writer
                .add(out.ranges(place + at, len as usize)?, packed)
                .map_err(failed)?;
            blocks.push(Block { len, sha256 });
            at = next_snapshot_chunk_offset(at, len, DISK_SNAPSHOT_ALIGN as u64);
            unsafe_bytes += len as usize;
            DONE_MIB.fetch_add(mib, Ordering::Relaxed);
        }
        let is_last = blocks.len() == count;
        if writer.step().map_err(failed)? && (is_last || unsafe_bytes >= FLUSH_BYTES) {
            writer.flush().await.map_err(failed)?;
            unsafe_bytes = 0;
            if is_last {
                break;
            }
        }
        crate::spare_work::help(now_nanos() + STEP_NS);
        checkpoint().await;
        // The job ends when the store opened again.
        out.store(|_| ())?;
    }
    let byte_len = head.span_blocks(&blocks)?.1;
    for (i, piece) in head.finish(&key, &blocks)?.chunks(PIECE).enumerate() {
        out.write(place + (i * PIECE) as u64, piece).await?;
    }
    out.flush().await?;

    let (vcpus, home_seq) = (entry.vcpu_count, entry.home_write_seq);
    let entry = SnapshotStoreSlot {
        offset: place,
        byte_len,
        ..entry
    };
    let named = out
        .change_index(|store| store.index.add_copy(entry, version, rank == Rank::Prepared))
        .await;
    if named.is_err() {
        // The drive can lose this entry. The next change of the index removes it for sure.
        out.store(|store| store.remove(&key))?;
    }
    named?;
    crate::kprintln!(
        "[vm-snapshot-store] persisted '{key}' ({} MiB for {} chunks, vcpus={vcpus}, home_seq={home_seq}) in {} us, {size_ms} ms of it for the size, {} requests at one time",
        byte_len >> 20,
        blocks.len(),
        now_nanos().saturating_sub(began) / 1_000,
        writer.most(),
    );
    Ok(())
}

async fn make_room(
    out: &Output,
    rank: Rank,
    key: &str,
    version: u64,
    byte_len: u64,
) -> Result<u64, String> {
    Ok(match rank {
        Rank::Prepared => {
            let place = out.change_index(|store| {
                store
                    .index
                    .make_room_for_prepared(store.capacity, byte_len, key, version)
            });
            let Some((place, _)) = place.await? else {
                super::change_note(key, |note| {
                    (note.version, note.mib) = (version, byte_len.div_ceil(1 << 20) as u32)
                });
                return Err(String::from("no free place for a prepared program"));
            };
            place
        }
        Rank::System => {
            let place = out.change_index(|store| {
                let mut quiet = StackPreparedKeys::new();
                quiet.collect_prepared(&store.index.notes);
                let (index, capacity) = (&mut store.index, store.capacity);
                let (place, mut removed) = [true, false].into_iter().find_map(|keeps_old| {
                    index.make_room_for_system(capacity, byte_len, key, keeps_old)
                })?;
                removed.retain(|k| !quiet.contains(k));
                Some((place, removed))
            });
            let (place, removed) = place.await?.ok_or_else(|| {
                super::grow::request_demand(byte_len);
                let mut msg = String::with_capacity(48);
                write_snapshot_mib_err_into(&mut msg, "no free place for ", byte_len);
                msg
            })?;
            if !removed.is_empty() {
                super::grow::request_demand(byte_len);
            }
            removed
                .iter()
                .for_each(|key| vm_snapshot_host::tell_removed(key));
            place
        }
        Rank::Person => {
            let place = out.change_index(|store| {
                // Prepared slots are reproducible; base containers are never evicted for kept apps.
                let mut quiet = StackPreparedKeys::new();
                quiet.collect_prepared(&store.index.notes);
                let (place, mut removed) = store.index.make_room(store.capacity, byte_len, key)?;
                removed.retain(|key| !quiet.contains(key));
                Some((place, removed))
            });
            let place = place.await?;
            let (place, removed) = place.ok_or_else(|| {
                super::grow::request_demand(byte_len);
                let prefix = prefixed_err(STORE_FILE_PATH, " is too small for ");
                let mut msg = String::with_capacity(prefix.len() + 24);
                write_snapshot_mib_err_into(&mut msg, &prefix, byte_len);
                msg
            })?;
            if !removed.is_empty() {
                super::grow::request_demand(byte_len);
            }
            removed
                .iter()
                .for_each(|key| vm_snapshot_host::tell_removed(key));
            place
        }
    })
}

pub(super) struct Output {
    pub(super) number: u64,
    disk: nvme::OpenDisk,
}

impl Output {
    pub(super) async fn open() -> Result<Self, String> {
        let mut limit = now_nanos() + OPEN_LIMIT_NS;
        loop {
            if let Some(store) = ensure_store_open(&mut STORE.lock()) {
                return Ok(Self {
                    number: store.number,
                    disk: store.disk,
                });
            }
            if super::create::is_running() || super::grow::is_away() {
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
                    .unwrap_or_else(|| prefixed_err(STORE_FILE_PATH, " unavailable")));
            }
            if now_nanos() >= limit {
                return Err(prefixed_err(STORE_FILE_PATH, " unavailable"));
            }
            checkpoint().await;
        }
    }

    pub(super) fn store<T>(&self, act: impl FnOnce(&mut StoreBacking) -> T) -> Result<T, String> {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == self.number);
        store
            .map(act)
            .ok_or_else(|| prefixed_err(STORE_FILE_PATH, " opened again"))
    }

    pub(super) async fn change_index<T>(
        &self,
        change: impl FnOnce(&mut StoreBacking) -> T,
    ) -> Result<T, String> {
        let value = self.store(|store| {
            store.changes += 1;
            change(store)
        })?;
        write_index(self.number)
            .await
            .map_err(|error| prefixed_err("write CRANIDX1 bank: ", error))?;
        Ok(value)
    }

    fn ranges(&self, at: u64, len: usize) -> Result<Vec<(u64, usize)>, String> {
        let ranges = self.store(|store| store.translate_slices(at, len))?;
        ranges.ok_or_else(|| String::from("snapshot store write out of extent bounds"))
    }

    pub(super) async fn read(&mut self, at: u64, len: usize) -> Result<Vec<u8>, String> {
        let ranges = self.ranges(at, len)?;
        let (disk, result) = run(nvme::Job::read(self.disk, ranges)).await;
        self.disk = disk;
        checkpoint().await;
        result.map_err(|error| prefixed_err("read a copy: ", error))
    }

    pub(super) async fn write(&mut self, at: u64, data: &[u8]) -> Result<(), String> {
        while nvme::has_lost_write(self.disk).map_err(failed)? {
            checkpoint().await;
        }
        let ranges = self.ranges(at, data.len())?;
        self.command(nvme::Job::write(self.disk, ranges, data.to_vec()))
            .await
    }

    pub(super) async fn flush(&mut self) -> Result<(), String> {
        self.command(nvme::Job::flush(self.disk)).await
    }

    async fn command(&mut self, job: nvme::Job) -> Result<(), String> {
        let (disk, result) = run(job).await;
        self.disk = disk;
        // The drive takes one command at a time. In this pass the running programs can use it.
        checkpoint().await;
        result.map(drop).map_err(failed)
    }
}
