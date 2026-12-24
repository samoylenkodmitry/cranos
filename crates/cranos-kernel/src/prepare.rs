//! Starts programs before a person needs them and keeps their memory, so the first click continues the
//! program. The rules are in [`cranos_runtime::prepare`].
//!
//! One program at a time starts without a window, without sound and without the network. After its first
//! picture is complete it is kept like a program that a person closed. A program that CranOS cannot keep
//! gets one try for each version of its image. The last used one of these programs starts too, after all
//! others. It then stands still in the memory and waits for the click. Nothing of the person is in such a guest, so CranOS can end
//! it at any time.

use crate::cpu::now_nanos;
use crate::home_mark;
use crate::live_window::{self, catalog};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::prepare::{Computer, Look, Pictures, START_PLACES, Signs, last_used, order};
use cranos_runtime::program_note::{ProgramNote, change, use_now};
use cranos_runtime::render::Backend;
use cranos_runtime::vm_snapshot::{SnapshotImage, cache_name};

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
/// The processor is hot from here on.
const HOT_C: u8 = 80;

/// The state of the program that starts now.
enum Phase {
    Starts,
    /// The first picture is complete. CranOS cannot keep the program, so the guest stands still until the click.
    Waits,
    /// The guest writes its files and CranOS copies its memory.
    Saves(CloseWait),
    /// The program gets the signal to end.
    Ends { until_ns: u64 },
    /// The guest writes its files.
    Writes { until_ns: u64 },
}

struct Job {
    entry: Entry,
    key: String,
    version: u64,
    instance: u64,
    surface: u64,
    began_ns: u64,
    pictures: Pictures,
    /// CranOS cannot keep this program. It waits in the memory.
    waits: bool,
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
    version: u64,
    waits: bool,
}

type Search = Pin<Box<dyn Future<Output = Option<Candidate>> + Send>>;

/// The program that starts now.
static JOB: SpinMutex<Option<Job>> = SpinMutex::new(None);
/// The program that stands still until the click.
static WAITING: SpinMutex<Option<Job>> = SpinMutex::new(None);
static SEARCH: SpinMutex<Option<Search>> = SpinMutex::new(None);
static NEXT_SEARCH_NS: AtomicU64 = AtomicU64::new(0);
static NEXT_PASS_NS: AtomicU64 = AtomicU64::new(0);
/// The versions that this boot has tried, and the way: true for a program that waits in the memory. A start
/// by a person allows the next try.
static TRIED: SpinMutex<Vec<(String, u64, bool)>> = SpinMutex::new(Vec::new());
/// The copies whose home has not changed since they were made. This boot asks once.
static CHECKED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
/// The programs that a person started. The index of the store gets them in a quiet moment.
static USED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
/// A model of the assistant in the list of uses. No program can have this name.
const MODEL: &str = "@model";
/// CranOS decides once after a power on whether the graphics service starts for a prepared program.
static CARD_DECIDED: AtomicBool = AtomicBool::new(false);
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
    JOB.lock().is_some() || WAITING.lock().is_some()
}

/// The program that CranOS prepares now and the programs that it could not keep.
pub fn status_json() -> String {
    let (now, waiting) = (job_json(&JOB), job_json(&WAITING));
    let tried: Vec<_> = TRIED.lock().iter().map(|(key, ..)| format!("{key:?}")).collect();
    format!("{{\"now\":{now},\"waiting\":{waiting},\"tried\":[{}]}}", tried.join(","))
}

fn job_json(slot: &SpinMutex<Option<Job>>) -> String {
    slot.lock().as_ref().map_or_else(
        || String::from("null"),
        |job| {
            let step = match job.phase {
                Phase::Starts if job.still => "stands still",
                Phase::Waits => "waits",
                Phase::Starts => "starts",
                Phase::Saves(_) => "saves",
                Phase::Ends { .. } | Phase::Writes { .. } => "ends",
            };
            format!("{{\"app_key\":{:?},\"step\":\"{step}\",\"surface\":{}}}", job.key, job.surface)
        },
    )
}

/// A person starts this program and nothing else. Returns its surface when it already starts or waits.
/// It then has its window.
pub fn click(entry: &Entry) -> Option<u64> {
    let of = |slot: &SpinMutex<Option<Job>>| {
        slot.lock().take_if(|job| job.entry == *entry && matches!(job.phase, Phase::Starts | Phase::Waits))
    };
    let job = of(&JOB).or_else(|| of(&WAITING))?;
    let shown = live_window::reveal(job.surface);
    crate::svm_smp::set_background(job.surface, false);
    crate::svm_smp::set_still(job.surface, false);
    if !shown {
        return None;
    }
    crate::kprintln!("[prepare] a person opened '{}'", job.entry.label);
    note_used(&job.key);
    Some(job.surface)
}

/// A model of the assistant uses the graphics card.
pub fn note_model() {
    let mut used = USED.lock();
    used.retain(|other| other != MODEL);
    used.push(MODEL.into());
}

/// The person needs the graphics card. Returns true while a prepared program still ends for it. The
/// graphics service keeps the card when it shows the desktop, so nothing ends then.
pub fn gives_card() -> bool {
    crate::gpu_bridge::gives_card_back() && {
        NEXT_PASS_NS.store(0, Ordering::Relaxed);
        poll(0, false);
        want(|job| job.entry.render == Some(Backend::Venus))
    }
}

/// The start of the graphics service can blank the screen, and the service can keep the card until the next
/// power on. So CranOS starts it before the first input or not at all. The last user of the card has it
/// again. This can be a program that CranOS cannot keep, a program with a card of its own or a model.
fn start_card(untouched: bool) {
    if CARD_DECIDED.load(Ordering::Relaxed) || (untouched && !store::is_open()) {
        return;
    }
    CARD_DECIDED.store(true, Ordering::Relaxed);
    if !untouched
        || !crate::system_config::waiting_program()
        || crate::vram_arbiter::mode() != crate::vram_arbiter::VramPoolMode::DesktopOnly {
        return;
    }
    let notes = store::notes();
    let catalog = catalog();
    let mut users: Vec<_> = catalog
        .iter()
        .filter(|entry| matches!(entry.render, Some(Backend::Venus | Backend::DirectGpu)))
        .map(|entry| (crate::session_end::memory_name(entry), Some(entry)))
        .collect();
    users.push((MODEL.into(), None));
    let names: Vec<_> = users.iter().map(|(key, _)| (key.clone(), 0)).collect();
    let Some((key, Some(entry))) = last_used(&names, &notes).map(|last| users.swap_remove(last)) else { return };
    let waits = notes.iter().any(|note| note.key == key && note.refused != 0);
    if waits && entry.render == Some(Backend::Venus) && can_prepare(entry) {
        crate::kprintln!("[prepare] '{}' used the graphics card last", entry.label);
        crate::gpu_bridge::prewarm_service_if_idle();
    }
}

/// Returns true while a job has something that a person needs. The main loop ends it.
fn want(has: impl Fn(&Job) -> bool) -> bool {
    let ends = |slot: &SpinMutex<Option<Job>>| {
        slot.lock().as_mut().filter(|job| has(job)).map(|job| job.wanted = true).is_some()
    };
    // Both must hear it.
    ends(&JOB) | ends(&WAITING)
}

/// The settings of a container as a number that is never 0. The name in the launcher is no setting.
fn settings(entry: &Entry) -> u32 {
    let mut unnamed = entry.clone();
    unnamed.label = String::from("x");
    let text = cranos_runtime::linux_app::format_catalog(&[unnamed]).unwrap_or_default();
    text.bytes().fold(0x811c_9dc5u32, |hash, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)).max(1)
}

/// A prepared copy runs with the settings of its own start. After a change of the settings it is worthless.
fn drop_changed(key: &str) {
    let Some(now) = catalog().iter().find(|entry| crate::session_end::memory_name(entry) == key).map(settings) else {
        return;
    };
    let changed = |note: &ProgramNote| note.key == key && note.settings != 0 && note.settings != now;
    if copies::is_prepared(key) && store::notes().iter().any(changed) {
        crate::session_end::delete_memory(key);
    }
}

/// A person starts this program. CranOS uses its home for nothing else.
pub async fn make_way(target: &Entry, key: &str) {
    note_used(key);
    let owns_card = target.render == Some(Backend::DirectGpu);
    let has = |job: &Job| {
        job.key == key
            || (owns_card && job.entry.render == Some(Backend::Venus))
            || (target.home.is_some() && job.entry.home == target.home)
            || (target.home_dir.is_some() && job.entry.home_dir == target.home_dir)
    };
    // This start can hold the list of the guests, so it only asks.
    while want(has) || (owns_card && crate::gpu_bridge::ends_without_clients()) {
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

/// A person starts a program again without its memory. A prepared copy that ended early does not come back.
pub fn start_fresh(key: &str) {
    let mut started = STARTED.lock();
    let Some(at) = started.iter().position(|(other, _)| other == key) else { return };
    let (_, began_ns) = started.swap_remove(at);
    drop(started);
    if now_nanos().saturating_sub(began_ns) < EARLY_NS {
        crate::kprintln!("[prepare] '{key}' does not go on from its prepared copy");
        store::change_note(key, |note| note.refused = BUILD);
    }
}

/// A person installed this program with CranOS.
pub fn note_installed(entry: &Entry) {
    INSTALLED.lock().push(crate::session_end::memory_name(entry));
    look_again();
}

fn note_used(key: &str) {
    forget_try(key);
    if copies::program_label(key).is_some() {
        let mut used = USED.lock();
        used.retain(|other| other != key);
        used.push(key.into());
    }
}

/// Runs in the main loop. `rests_ns`: the time since the last input of the person. `untouched`: no input
/// since the power on.
pub fn poll(rests_ns: u64, untouched: bool) {
    let now = now_nanos();
    if now < NEXT_PASS_NS.load(Ordering::Relaxed) {
        return;
    }
    NEXT_PASS_NS.store(now + PASS_NS, Ordering::Relaxed);
    let computer = look_at_computer(rests_ns.min(now.saturating_sub(REQUEST_NS.load(Ordering::Relaxed))));
    start_card(untouched && REQUEST_NS.load(Ordering::Relaxed) == 0);
    if !computer.works {
        write_uses();
    }
    if crate::session_end::is_active() {
        store::save::cancel_prepared();
    }
    let waiting = WAITING.lock().take();
    if let Some(mut waiting) = waiting {
        if watch(&mut waiting, &computer, now) {
            *WAITING.lock() = Some(waiting);
        } else {
            look_again();
        }
    }
    let job = JOB.lock().take();
    if let Some(mut job) = job {
        // The search belongs to the time before this job.
        *SEARCH.lock() = None;
        if watch(&mut job, &computer, now) {
            let slot = if matches!(job.phase, Phase::Waits) { &WAITING } else { &JOB };
            *slot.lock() = Some(job);
        }
        return;
    }
    let mut search = SEARCH.lock();
    if crate::session_end::is_active() || !computer.has_time() || !store::is_open() {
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
        works: crate::app_installer::snapshot().active_install.is_some()
            || crate::tools::is_building()
            || crate::file_ops::is_busy()
            || live_window::is_starting()
            || crate::session_end::is_active(),
        hot: crate::power::snapshot().temp_c.is_some_and(|temp| temp >= HOT_C),
        free_bytes: crate::mem::free_guest_ram_bytes() as u64 + copies::spare_bytes(),
        free_places: crate::tools::free_places(),
    }
}

/// Returns the next program without a copy that its next start can use.
async fn next_program() -> Option<Candidate> {
    let (mut found, mut cannot) = (Vec::new(), Vec::new());
    let notes = store::notes();
    for (index, entry) in catalog().iter().enumerate() {
        if !can_prepare(entry) || live_window::is_in_use(index) {
            continue;
        }
        let key = crate::session_end::memory_name(entry);
        drop_changed(&key);
        let disk = entry.disk();
        let image = crate::read_later::read_later(|| {
            crate::svm_mmio::GuestDiskFile::open(&disk).ok().and_then(|mut file| file.snapshot_image())
        });
        let Some(image) = image.await.filter(|image| image.has_identity()) else { continue };
        let version = image.version();
        let waits = notes.iter().any(|note| note.key == key && note.refuses(version, BUILD));
        if waits {
            cannot.push(Candidate { entry: entry.clone(), index, key, version, waits });
            continue;
        }
        if has_tried(&key, version, false)
            || !gets_card(entry)
            || !store::can_prepare(&key, version)
            || has_copy(entry, &key, image).await
        {
            continue;
        }
        found.push(Candidate { entry: entry.clone(), index, key, version, waits });
        cranos_runtime::checkpoint().await;
    }
    let programs: Vec<_> = found.iter().map(|one| (one.key.clone(), one.version)).collect();
    match order(&programs, &notes, BUILD).first() {
        Some(&first) => Some(found.swap_remove(first)),
        None => next_waiting(cannot, &notes),
    }
}

/// CranOS can start this program alone, without a headset and without a folder of the person.
fn can_prepare(entry: &Entry) -> bool {
    entry.mounts.is_empty()
        && entry.program() != "zygote"
        && !entry.vrbus
        && entry.vr_grant.is_none()
        && entry.render != Some(Backend::DirectGpu)
        && !crate::app_registry::shares_home(entry)
}

/// A program with the graphics card needs the running graphics service and leaves one place free for the
/// person. [`start_card`] decides about the start of the service.
fn gets_card(entry: &Entry) -> bool {
    entry.render != Some(Backend::Venus) || crate::gpu_bridge::free_client_places() >= START_PLACES
}

/// Returns true when the next start continues a copy. A changed home makes a copy worthless.
async fn has_copy(entry: &Entry, key: &str, image: SnapshotImage) -> bool {
    let number = match copies::get_snapshot(&cache_name(key)) {
        Some(snap) => match &snap.manifest.platform {
            Some(platform) if platform.image == image => Some(platform.home_write_seq),
            _ => None,
        },
        None if store::has_version(key, image.version()) => store::home_seq(key),
        None => None,
    };
    let Some(number) = number else { return false };
    let checked = (String::from(key), number);
    if !entry.has_persistent_home() || CHECKED.lock().contains(&checked) {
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
        CHECKED.lock().push(checked);
    }
    same
}

/// Returns the last used one of the programs that CranOS cannot keep. A switch in Settings turns this off.
fn next_waiting(mut programs: Vec<Candidate>, notes: &[ProgramNote]) -> Option<Candidate> {
    if !crate::system_config::waiting_program() {
        return None;
    }
    let versions: Vec<_> = programs.iter().map(|one| (one.key.clone(), one.version)).collect();
    let last = programs.swap_remove(last_used(&versions, notes)?);
    if let Some(waiting) = &mut *WAITING.lock() {
        // The one that waits already gives its place to a program that was used later.
        waiting.wanted |= waiting.key != last.key;
        return None;
    }
    (!has_tried(&last.key, last.version, true) && gets_card(&last.entry)).then_some(last)
}

fn has_tried(key: &str, version: u64, waits: bool) -> bool {
    TRIED.lock().iter().any(|(tried, of, way)| tried == key && *of == version && *way == waits)
}

fn start(Candidate { entry, index, key, version, waits }: Candidate, now: u64) {
    // The list of programs can be another one now.
    if catalog().get(index) != Some(&entry) {
        return;
    }
    TRIED.lock().push((key.clone(), version, waits));
    match crate::tools::prepare_guest(index, entry.clone()) {
        Ok((instance, surface)) => {
            crate::kprintln!("[prepare] '{}' starts without a window", entry.label);
            *JOB.lock() = Some(Job {
                entry,
                key,
                version,
                instance,
                surface,
                began_ns: now,
                pictures: Pictures::default(),
                waits,
                wanted: false,
                still: false,
                phase: Phase::Starts,
            });
        }
        Err(reason) => crate::kprintln!("[prepare] '{}' cannot start: {reason}", entry.label),
    }
}

/// Somebody needs what this guest has.
fn is_needed(job: &Job, computer: &Computer) -> bool {
    job.wanted
        || !catalog().contains(&job.entry)
        || (job.waits && !crate::system_config::waiting_program())
        || crate::session_end::is_active()
        || crate::app_installer::snapshot().active_install.is_some()
        || crate::file_ops::is_busy()
        || computer.free_places == 0
        || job.entry.render == Some(Backend::Venus) && crate::gpu_bridge::free_client_places() == 0
        || computer.free_bytes < LEAST_BYTES
}

/// Returns false when the guest has ended.
fn watch(job: &mut Job, computer: &Computer, now: u64) -> bool {
    let Some(count) = live_window::hidden_pictures(job.surface) else {
        finish(job, now);
        return false;
    };
    if matches!(job.phase, Phase::Starts | Phase::Waits) && is_needed(job, computer) {
        crate::kprintln!("[prepare] '{}' ends. CranOS needs its place.", job.entry.label);
        forget_try(&job.key);
        end(job);
        return true;
    }
    let label = &job.entry.label;
    match &mut job.phase {
        Phase::Starts => {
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
                    forget_try(&job.key);
                    end(job);
                }
                Look::NoPicture => {
                    crate::kprintln!("[prepare] '{label}' shows no window");
                    refuse(job, true);
                }
                Look::Complete if job.waits => {
                    let passed = now.saturating_sub(job.began_ns) / 1_000_000;
                    crate::kprintln!("[prepare] '{label}' waits for the click after {passed} ms");
                    job.still = crate::svm_smp::set_still(job.surface, true);
                    job.phase = Phase::Waits;
                }
                Look::Complete => save(job, now),
            }
        }
        Phase::Saves(wait) => {
            if wait.update(now, home_mark::save_order(job.surface)) == Step::Quit {
                crate::kprintln!("[prepare] '{label}' cannot be kept");
                refuse(job, false);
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
        Phase::Waits | Phase::Ends { .. } | Phase::Writes { .. } => {}
    }
    true
}

fn save(job: &mut Job, now: u64) {
    if !home_mark::save_order(job.surface).is_some_and(|order| order.copies())
        || !live_window::comes_back_whole(job.surface)
    {
        crate::kprintln!("[prepare] CranOS cannot keep the memory of '{}'", job.entry.label);
        refuse(job, false);
    } else if home_mark::can_keep(job.surface) && home_mark::save(job.surface, true) {
        job.phase = Phase::Saves(CloseWait::new(now, home_mark::wait_ns()));
    } else {
        // This says nothing about the program.
        end(job);
    }
}

/// CranOS does not try to keep this version again, also not after a restart.
fn refuse(job: &mut Job, no_window: bool) {
    let version = job.version;
    store::change_note(&job.key, |note| {
        (note.version, note.refused, note.no_window) = (version, BUILD, no_window);
    });
    look_again();
    end(job);
}

/// Ends the guest. A program with a home first writes its files.
fn end(job: &mut Job) {
    if core::mem::take(&mut job.still) {
        crate::svm_smp::set_still(job.surface, false);
    }
    if !job.entry.has_persistent_home() || !live_window::end_hidden(job.surface) {
        crate::tools::close_guest(job.instance, true);
        job.phase = Phase::Writes { until_ns: u64::MAX };
        return;
    }
    job.phase = Phase::Ends { until_ns: now_nanos() + END_NS };
}

fn finish(job: &Job, now: u64) {
    if !matches!(job.phase, Phase::Saves(_)) {
        return;
    }
    let label = &job.entry.label;
    let Some(snap) = copies::get_snapshot(&cache_name(&job.key)) else {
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
    TRIED.lock().retain(|(tried, ..)| tried != key);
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
