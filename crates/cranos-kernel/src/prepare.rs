//! Starts programs before a person needs them and keeps their memory, so the first click continues the
//! program. The rules are in [`cranos_runtime::prepare`].
//!
//! One program at a time starts without a window, without sound and without the network. After its first
//! picture is complete it is kept like a program that a person closed. A program that CranOS cannot keep
//! gets one try for each version of its image. Nothing of the person is in such a guest, so CranOS can end
//! it at any time.

use crate::cpu::now_nanos;
use crate::home_mark;
use crate::live_window::{self, catalog};
use crate::session_end::{memory_name, own_name};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::kernel_client_tasks_tray_hotpath::select_first_prepare_candidate;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;
use cranos_runtime::kernel_zim_config_hotpath::{
    PrepareJobView, prepare_entry_settings_hash, write_prepare_now_prefix,
    write_prepare_tried_suffix,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::prepare::{Computer, Look, Pictures, START_PLACES, Signs};
use cranos_runtime::program_note::{ProgramNote, change, use_now};
use cranos_runtime::render::Backend;
use cranos_runtime::vm_snapshot::SnapshotImage;

const SECOND: u64 = 1_000_000_000;
/// The time between two looks at the program.
const PASS_NS: u64 = SECOND / 20;
/// The time between two searches when nothing tells of a change.
const SEARCH_NS: u64 = 300 * SECOND;
/// The program gets this time to end by itself, then its guest gets it to write the files.
const END_NS: u64 = 5 * SECOND;
/// A guest that runs needs this much for its next pages.
const LEAST_BYTES: u64 = 1 << 30;
/// A program that ends so soon after a start from its prepared copy does not work with this copy.
const EARLY_NS: u64 = 60 * SECOND;
/// This build of CranOS. Another one can perhaps keep a program that this one cannot.
const BUILD: u32 = (crate::local_time::BUILT / 60) as u32;

/// The state of the program that starts now.
enum Phase {
    Starts,
    /// The guest writes its files and CranOS copies its memory.
    Saves(CloseWait),
    /// The program gets the signal to end.
    Ends { until_ns: u64 },
    /// The guest writes its files.
    Writes { until_ns: u64 },
}

struct Job {
    entry: Entry,
    /// The name of the copy. Programs with one home have one copy.
    key: String,
    /// The name of the program in the notes.
    own: String,
    version: u64,
    instance: u64,
    surface: u64,
    began_ns: u64,
    pictures: Pictures,
    /// A start of a person needs the home of this program.
    wanted: bool,
    /// All processors of the guest stand still.
    still: bool,
    phase: Phase,
}

struct Candidate {
    entry: Entry,
    index: usize,
    key: String,
    own: String,
    version: u64,
}

type Search = Pin<Box<dyn Future<Output = Option<Candidate>> + Send>>;

static JOB: SpinMutex<Option<Job>> = SpinMutex::new(None);
static SEARCH: SpinMutex<Option<Search>> = SpinMutex::new(None);
static NEXT_SEARCH_NS: AtomicU64 = AtomicU64::new(0);
static NEXT_PASS_NS: AtomicU64 = AtomicU64::new(0);
/// The versions that this boot has tried. A start by a person allows the next try.
static TRIED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
/// The copies whose home has not changed since they were made. This boot asks once.
static CHECKED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
/// The programs that a person started. The index of the store gets them in a quiet moment.
static USED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
/// The programs that a person installed. The index gets them like [`USED`].
static INSTALLED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

/// The last request over the network that changes something.
static REQUEST_NS: AtomicU64 = AtomicU64::new(0);
/// The programs that started from a prepared copy, and the time of the start.
static STARTED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());

/// A program was added, or it ended.
pub fn look_again() {
    NEXT_SEARCH_NS.store(0, Ordering::Release);
}

/// Somebody controls this computer from another one.
pub fn note_request() {
    REQUEST_NS.store(now_nanos(), Ordering::Relaxed);
}

/// CranOS still ends a program that nobody waits for.
pub fn is_running() -> bool {
    JOB.lock().is_some()
}

/// Ends the program at once. A person does not wait for it.
pub fn abandon() {
    let job = JOB.lock().take();
    if let Some(mut job) = job {
        stop(&mut job);
        *JOB.lock() = Some(job);
    }
}

/// The program that CranOS prepares now and the programs that it could not keep.
pub fn status_json() -> String {
    let mut out = String::with_capacity(128);
    {
        let job = JOB.lock();
        let now = job.as_ref().map(|job| {
            let step = match job.phase {
                Phase::Starts if job.still => "waits",
                Phase::Starts => "starts",
                Phase::Saves(_) => "saves",
                Phase::Ends { .. } | Phase::Writes { .. } => "ends",
            };
            PrepareJobView {
                app_key: &job.key,
                step,
                surface: job.surface,
            }
        });
        write_prepare_now_prefix(&mut out, now);
    }
    let tried = TRIED.lock();
    write_prepare_tried_suffix(&mut out, tried.iter().map(|(key, _)| key.as_str()));
    out
}

/// A person starts this program and nothing else. Returns its surface when it already starts or waits.
/// It then has its window. A program that shares its container also takes the guest of another one.
pub fn click(index: usize, entry: &Entry) -> Option<u64> {
    if !is_running() {
        return None;
    }
    let group = crate::app_registry::shares_home(entry).then(|| memory_name(entry));
    let mut slot = JOB.lock();
    let job = slot.take_if(|job| {
        (job.entry == *entry || group.as_ref() == Some(&job.key)) && matches!(job.phase, Phase::Starts)
    })?;
    drop(slot);
    if !crate::zygote_bridge::reveal(job.surface, index, entry) {
        *JOB.lock() = Some(job);
        return None;
    }
    let shown = live_window::reveal(job.surface, entry);
    crate::svm_smp::set_background(job.surface, false);
    crate::svm_smp::set_still(job.surface, false);
    if !shown {
        return None;
    }
    crate::boot_trace::maybe_record_first_app_pixel(job.surface);
    crate::kprintln!("[prepare] a person opened '{}'", entry.label);
    note_opened(entry);
    Some(job.surface)
}

/// The settings of a container as a number that is never 0. The name in the launcher is no setting.
fn settings(entry: &Entry) -> u32 {
    let mut scratch = String::with_capacity(128);
    if crate::app_registry::shares_home(entry)
        && let Some(host) = entry.group_host()
    {
        return prepare_entry_settings_hash(&host, &mut scratch);
    }
    prepare_entry_settings_hash(entry, &mut scratch)
}

/// A prepared copy runs with the settings of its own start. After a change of the settings it is worthless.
fn drop_changed(key: &str) {
    if !copies::is_prepared(key) {
        return;
    }
    let Some(now) = catalog().iter().find(|entry| memory_name(entry) == key).map(settings) else {
        return;
    };
    let changed = |note: &ProgramNote| note.key == key && note.settings != 0 && note.settings != now;
    if store::with_notes(|notes| notes.iter().any(changed)) {
        crate::session_end::delete_memory(key);
    }
}

/// A person opens this program. A job of CranOS itself is no use.
pub fn note_opened(entry: &Entry) {
    let own = own_name(entry);
    TRIED.lock().retain(|(tried, _)| *tried != own);
    if catalog().iter().any(|entry| own_name(entry) == own) {
        let mut used = USED.lock();
        // The copy of a shared container is as important as its last used program.
        for name in [memory_name(entry), own] {
            used.retain(|other| *other != name);
            used.push(name);
        }
    }
}

/// This program starts now. CranOS uses its home for nothing else.
pub async fn make_way(target: &Entry, key: &str) {
    let same_home = |job: &Job| {
        job.key == key
            || (target.home.is_some() && job.entry.home == target.home)
            || (target.home_dir.is_some() && job.entry.home_dir == target.home_dir)
    };
    loop {
        {
            let mut slot = JOB.lock();
            let Some(job) = slot.as_mut().filter(|job| same_home(job)) else { break };
            // The main loop ends it. This start can hold the list of the guests.
            job.wanted = true;
        }
        cranos_runtime::checkpoint().await;
    }
    drop_changed(key);
    let prepared = copies::is_prepared(key);
    let mut started = STARTED.lock();
    started.retain(|(other, _)| other != key);
    if prepared {
        started.push((key.into(), now_nanos()));
    }
}

/// A person needs the memory of a program that CranOS prepares. Returns false when nothing is prepared now.
pub fn gives_memory() -> bool {
    let mut slot = JOB.lock();
    let Some(job) = slot.as_mut() else { return false };
    job.wanted = true;
    true
}

/// A person starts a program again without its memory. A prepared copy that ended early does not come back.
pub fn start_fresh(entry: &Entry) {
    let key = memory_name(entry);
    let mut started = STARTED.lock();
    let Some(at) = started.iter().position(|(other, _)| *other == key) else { return };
    let (_, began_ns) = started.swap_remove(at);
    drop(started);
    if now_nanos().saturating_sub(began_ns) < EARLY_NS {
        crate::kprintln!("[prepare] '{key}' does not go on from its prepared copy");
        store::change_note(&own_name(entry), |note| note.refused = BUILD);
    }
}

/// A person installed this program with CranOS.
pub fn note_installed(entry: &Entry) {
    INSTALLED.lock().push(own_name(entry));
    look_again();
}

/// Runs in the main loop. `rests_ns`: the time since the last input of the person.
pub fn poll(rests_ns: u64) {
    let now = now_nanos();
    if now < NEXT_PASS_NS.load(Ordering::Relaxed) {
        return;
    }
    NEXT_PASS_NS.store(now + PASS_NS, Ordering::Relaxed);
    let computer = look_at_computer(rests_ns.min(now.saturating_sub(REQUEST_NS.load(Ordering::Relaxed))));
    if !computer.works {
        write_uses();
    }
    if crate::session_end::is_active() {
        store::save::cancel_prepared();
    }
    let job = JOB.lock().take();
    if let Some(mut job) = job {
        // The search belongs to the time before this job.
        *SEARCH.lock() = None;
        if watch(&mut job, &computer, now) {
            *JOB.lock() = Some(job);
        }
        return;
    }
    let mut search = SEARCH.lock();
    let may_save = crate::store_key::can_save(crate::store_key::Kind::Programs);
    if crate::session_end::is_active() || !computer.has_time() || !store::is_open() || !may_save {
        *search = None;
        return;
    }
    if search.is_none() {
        if now < NEXT_SEARCH_NS.load(Ordering::Acquire)
            || !store::save::busy().is_empty()
            || !copies::has_base_snapshot("")
        {
            return;
        }
        NEXT_SEARCH_NS.store(now + SEARCH_NS, Ordering::Release);
        *search = Some(Box::pin(next_program()));
    }
    let Some(work) = search.as_mut() else { return };
    let Poll::Ready(found) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else { return };
    *search = None;
    drop(search);
    if let Some(candidate) = found {
        look_again();
        start(candidate, now);
    }
}

fn look_at_computer(rests_ns: u64) -> Computer {
    Computer {
        quiet_ns: rests_ns,
        full_screen: live_window::has_fullscreen_v2_window()
            || crate::svm::has_active_vr_guest()
            || crate::vr_host::is_busy(),
        works: crate::app_installer::is_installing()
            || crate::tools::is_building()
            || crate::file_ops::is_busy()
            || live_window::is_starting()
            || crate::session_end::is_active(),
        hot: crate::power::is_too_warm(),
        free_bytes: crate::guest_room::free_bytes(),
        free_places: crate::tools::free_places(),
    }
}

/// Returns the next program without a copy that its next start can use.
async fn next_program() -> Option<Candidate> {
    store::look_now().await;
    let mut found: Vec<(usize, String, String, u64)> = Vec::new();
    for (index, entry) in catalog().iter().enumerate() {
        if !can_prepare(entry) || !gets_card(entry) || live_window::is_in_use(index) {
            continue;
        }
        let (key, own) = (memory_name(entry), own_name(entry));
        drop_changed(&key);
        let disk = entry.disk();
        let image = crate::read_later::read_later(|| {
            crate::svm_mmio::GuestDiskFile::open(&disk).ok().and_then(|mut file| file.snapshot_image())
        });
        let Some(image) = image.await.filter(|image| image.has_identity()) else { continue };
        let version = image.version();
        if TRIED.lock().iter().any(|(tried, of)| *tried == own && *of == version)
            || !store::can_prepare(&key, version)
            // A closed program waits with its card. A preparation would end this card.
            || crate::gpu_bridge::parking::waits_for(&key)
            || has_copy(entry, &key, image).await
        {
            continue;
        }
        found.push((index, key, own, version));
        cranos_runtime::checkpoint().await;
    }
    let first = store::with_notes(|notes| {
        select_first_prepare_candidate(
            found.iter().map(|(_, _, own, ver)| (own.as_str(), *ver)),
            notes,
            BUILD,
        )
    })?;
    let (index, key, own, version) = found.swap_remove(first);
    let entry = catalog().get(index)?.clone();
    Some(Candidate {
        entry,
        index,
        key,
        own,
        version,
    })
}

/// The usual start of this program does not touch its saved home. A preparation would change the home, and
/// the click could not use it.
fn leaves_home(entry: &Entry) -> bool {
    entry.has_persistent_home() && crate::system_config::default_temporary(entry)
}

/// CranOS can start this program without a headset and without a folder of the person. A preparation saves
/// memory of the program, so the switch "Keep programs after a close" is for it too.
fn can_prepare(entry: &Entry) -> bool {
    entry.keep_memory
        && entry.mounts.is_empty()
        && !leaves_home(entry)
        && entry.program() != "zygote"
        && !entry.vrbus
        && entry.vr_grant.is_none()
        && entry.render != Some(Backend::DirectGpu)
}

/// A program with the graphics card leaves one place free for the person. CranOS does not start the
/// graphics service for a preparation, because the service takes the screen and ends a loaded model.
fn gets_card(entry: &Entry) -> bool {
    entry.render != Some(Backend::Venus) || crate::gpu_bridge::free_client_places() >= START_PLACES
}

/// Returns true when the next start continues a copy. A changed home makes a copy worthless.
async fn has_copy(entry: &Entry, key: &str, image: SnapshotImage) -> bool {
    let cache_key = SnapshotCacheNameBuf::from_slot(key);
    let number = match copies::get_snapshot(cache_key.as_str()) {
        Some(snap) => match &snap.manifest.platform {
            Some(platform) if platform.image == image => Some(platform.home_write_seq),
            _ => None,
        },
        None if store::has_version(key, image.version()) => store::home_seq(key),
        None => None,
    };
    let Some(number) = number else { return false };
    if !entry.has_persistent_home()
        || CHECKED
            .lock()
            .iter()
            .any(|(checked_key, checked_num)| *checked_num == number && checked_key == key)
    {
        return true;
    }
    let same = if let Some(home) = entry.home {
        match crate::guest_volume::ready(home).await {
            Ok(mut volume) => volume.read_fingerprint().await.is_none_or(|now| now == number),
            // The start of the program tells the reason.
            Err(_) => true,
        }
    } else {
        home_mark::may_continue(number, entry.home_dir.as_deref()).await
    };
    if same {
        CHECKED.lock().push((String::from(key), number));
    }
    same
}

fn start(Candidate { entry, index, key, own, version }: Candidate, now: u64) {
    // The list of programs can be another one now.
    if catalog().get(index) != Some(&entry) {
        return;
    }
    TRIED.lock().push((own.clone(), version));
    match crate::tools::prepare_guest(index, entry.clone()) {
        Ok((instance, surface)) => {
            crate::kprintln!("[prepare] '{}' starts without a window", entry.label);
            *JOB.lock() = Some(Job {
                entry,
                key,
                own,
                version,
                instance,
                surface,
                began_ns: now,
                pictures: Pictures::default(),
                wanted: false,
                still: false,
                phase: Phase::Starts,
            });
        }
        Err(reason) => crate::kprintln!("[prepare] '{}' cannot start: {reason}", entry.label),
    }
}

/// Returns false when the guest has ended.
fn watch(job: &mut Job, computer: &Computer, now: u64) -> bool {
    let Some(count) = live_window::hidden_pictures(job.surface) else {
        finish(job, now);
        return false;
    };
    let label = &job.entry.label;
    match &mut job.phase {
        Phase::Starts => {
            let needed = job.wanted
                || leaves_home(&job.entry)
                || !catalog().contains(&job.entry)
                || crate::session_end::is_active()
                || crate::app_installer::is_installing()
                || crate::file_ops::is_busy()
                || computer.free_places == 0
                || job.entry.render == Some(Backend::Venus) && crate::gpu_bridge::free_client_places() == 0
                || computer.free_bytes < LEAST_BYTES;
            if needed {
                crate::kprintln!("[prepare] '{label}' ends. CranOS needs its place.");
                forget_try(&job.own);
                end(job);
                return true;
            }
            let still = !computer.goes_on();
            if still != job.still && crate::svm_smp::set_still(job.surface, still) {
                job.still = still;
            }
            let signs = Signs {
                pictures: count,
                works: crate::svm_smp::works_now(job.surface),
                online: crate::net::guest::has_asked(job.surface),
                still,
            };
            match job.pictures.look(signs, now) {
                Look::Works => {}
                Look::Again => {
                    crate::kprintln!("[prepare] '{label}' stood still for too long");
                    forget_try(&job.own);
                    end(job);
                }
                Look::NoPicture => {
                    crate::kprintln!("[prepare] '{label}' shows no window");
                    refuse(job);
                }
                Look::Complete => save(job, now),
            }
        }
        Phase::Saves(wait) => {
            if wait.update(now, home_mark::save_order(job.surface)) == Step::Quit {
                crate::kprintln!("[prepare] '{label}' cannot be kept");
                refuse(job);
            }
        }
        Phase::Ends { until_ns } if now >= *until_ns => {
            home_mark::write_files(job.surface);
            job.phase = Phase::Writes { until_ns: now + END_NS };
        }
        Phase::Writes { until_ns } if now >= *until_ns => {
            crate::tools::close_guest(job.instance, true);
            *until_ns = u64::MAX;
        }
        Phase::Ends { .. } | Phase::Writes { .. } => {}
    }
    true
}

fn save(job: &mut Job, now: u64) {
    if !home_mark::save_order(job.surface).is_some_and(|order| order.copies())
        || !live_window::comes_back_whole(job.surface)
    {
        crate::kprintln!("[prepare] CranOS cannot keep the memory of '{}'", job.entry.label);
        refuse(job);
    } else if home_mark::can_keep(job.surface) && home_mark::save(job.surface, true) {
        job.phase = Phase::Saves(CloseWait::new(now, home_mark::wait_ns()));
    } else {
        // This says nothing about the program.
        end(job);
    }
}

/// CranOS does not try this version again, also not after a restart.
fn refuse(job: &mut Job) {
    let version = job.version;
    store::change_note(&job.own, |note| (note.version, note.refused) = (version, BUILD));
    end(job);
}

/// Ends the guest. A program with a home first writes its files.
fn end(job: &mut Job) {
    wake(job);
    if !job.entry.has_persistent_home() || !live_window::end_hidden(job.surface) {
        stop(job);
        return;
    }
    job.phase = Phase::Ends { until_ns: now_nanos() + END_NS };
}

fn wake(job: &mut Job) {
    if core::mem::take(&mut job.still) {
        crate::svm_smp::set_still(job.surface, false);
    }
}

fn stop(job: &mut Job) {
    wake(job);
    crate::tools::close_guest(job.instance, true);
    job.phase = Phase::Writes { until_ns: u64::MAX };
}

fn finish(job: &Job, now: u64) {
    if matches!(job.phase, Phase::Starts) {
        crate::kprintln!("[prepare] '{}' ended before its picture was complete", job.entry.label);
    }
    if !matches!(job.phase, Phase::Saves(_)) {
        return;
    }
    let label = &job.entry.label;
    let cache_key = SnapshotCacheNameBuf::from_slot(&job.key);
    let Some(snap) = copies::get_snapshot(cache_key.as_str()) else {
        crate::kprintln!("[prepare] '{label}' left no copy");
        return;
    };
    crate::kprintln!(
        "[prepare] '{label}' is ready after {} ms ({} MiB)",
        now.saturating_sub(job.began_ns) / 1_000_000,
        snap.chunk_frames.len() * 2,
    );
    let settings = settings(&job.entry);
    store::change_note(&job.key, |note| note.settings = settings);
}

fn forget_try(key: &str) {
    TRIED.lock().retain(|(tried, _)| tried != key);
}

fn write_uses() {
    if (USED.lock().is_empty() && INSTALLED.lock().is_empty()) || !store::is_open() {
        return;
    }
    let (used, installed) = (core::mem::take(&mut *USED.lock()), core::mem::take(&mut *INSTALLED.lock()));
    store::change_notes(|notes| {
        installed.iter().for_each(|key| change(notes, key, |note| note.installed = true));
        used.iter().for_each(|key| use_now(notes, key));
    });
}
