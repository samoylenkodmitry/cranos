use super::super::pack::Memory;
use super::super::{STORE_COMES, cancel_prefetch_for, close, wipe};
use super::head::Source;
use super::writer::write;
use crate::cpu::now_nanos;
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
use cranos_runtime::kernel_mmio_snap_tls_hotpath::estimate_snapshot_save_remaining_ns;
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::InlineList;
use cranos_runtime::session_end::Hold;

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
pub(super) static BEGAN_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static DONE_MIB: AtomicU64 = AtomicU64::new(0);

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

pub(in crate::vm_snapshot_store) fn remove_later(
    work: impl Future<Output = bool> + Send + 'static,
) {
    REMOVALS.lock().push(Box::pin(work));
}

/// Does one short step. Returns false when nothing waits.
pub fn step() -> bool {
    // All other work waits for the store that the growth closed.
    if super::super::grow::is_away() {
        return super::super::grow::step();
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
    let creating = super::super::create::step() | removing;
    // A poll can reach the other functions of this file, so it runs without the lock.
    let next = JOBS.lock().pop_front();
    let Some(mut job) = next else {
        // A cancelled job can leave work without a processor for it. This work still holds the memory.
        crate::spare_work::help(now_nanos() + super::super::STEP_NS);
        if super::super::create::is_ending() {
            close::stop();
            return creating || wipe::step(true);
        }
        super::super::find_lost();
        // The store closes for the growth and then forgets the heads of removed copies, so this work comes last.
        return creating
            || super::super::closed::step()
            || close::step()
            || wipe::step(false)
            || super::super::grow::step();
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
    if list.is_empty() && super::super::create::is_running() {
        let (done_mib, total_mib) = super::super::create::progress_mib().unwrap_or((0, 0));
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
        && super::super::has_slot(key)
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

pub(in crate::vm_snapshot_store) fn cancel_all(ends: impl Fn(&str) -> bool) {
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
        (service_runs && (super::super::create::is_running() || super::super::grow::is_away()))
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
    super::super::create::abandon();
    super::super::grow::abandon();
}
