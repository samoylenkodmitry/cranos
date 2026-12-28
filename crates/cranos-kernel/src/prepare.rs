//! Starts programs before a person needs them and keeps their memory, so the first click continues the
//! program. The rules are in [`cranos_runtime::prepare`].
//!
//! One program at a time starts without a window, without sound and without the network. After its first
//! picture is complete it is kept like a program that a person closed. A program that holds the graphics card
//! itself leaves the card in the service, see [`crate::kept_cards::takes_prepared`]. A program that CranOS
//! cannot keep gets one try for each version of its image. Nothing of the person is in such a guest, so CranOS can end
//! it at any time.
//!
//! A program that starts Temporary by default gets a copy with a new home. Each copy serves one start. It leaves the
//! RAM and the disk before the program goes on, so two sessions never share random numbers or a sign-in. CranOS makes
//! the next copy in the next quiet moment.
//!
//! A clean start is a preparation with an empty home. CranOS makes one for each version of a program that uses the
//! graphics card. It keeps only the files of the graphics driver. A temporary start, a new container and a program
//! that keeps no memory start with these files, see [`crate::compiled_shaders`].

use crate::cpu::now_nanos;
use crate::home_mark;
use crate::live_window::{self, catalog};
use crate::session_end::{memory_name, own_name, temporary_name};
use crate::svm::Session;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::container_shaders::clean_name;
use cranos_runtime::kernel_client_tasks_tray_hotpath::select_first_prepare_candidate;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;
use cranos_runtime::kernel_zim_config_hotpath::{
    PrepareJobView, prepare_entry_settings_hash, write_prepare_now_prefix,
    write_prepare_tried_suffix,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::prepare::{Computer, Look, Pictures, START_PLACES, Signs, can_start_clean, clean_entry, temporary_entry};
use cranos_runtime::program_note::{ProgramNote, change, use_now};
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::container_key;
use cranos_runtime::vm_snapshot::SnapshotImage;

const SECOND: u64 = 1_000_000_000;
const PASS_NS: u64 = SECOND / 20;
const SEARCH_NS: u64 = 300 * SECOND;
const END_NS: u64 = 5 * SECOND;
const LEAST_BYTES: u64 = 1 << 30;
const EARLY_NS: u64 = 60 * SECOND;
const BUILD: u32 = (crate::local_time::BUILT / 60) as u32;

enum Phase {
    Starts,
    Saves(CloseWait),
    Ends { until_ns: u64 },
    Writes { until_ns: u64 },
}

struct Job {
    entry: Entry,
    key: String,
    own: String,
    version: u64,
    instance: u64,
    surface: u64,
    began_ns: u64,
    kind: Kind,
    pictures: Pictures,
    wanted: bool,
    still: bool,
    phase: Phase,
}

struct Candidate {
    entry: Entry,
    index: usize,
    key: String,
    own: String,
    version: u64,
    kind: Kind,
}

#[derive(Clone)]
enum Kind {
    /// A copy of the program with its own home.
    Saved,
    /// A copy for the next Temporary start.
    Temporary,
    /// A start for the files of the graphics driver. They get this name.
    Clean(String),
}

type Search = Pin<Box<dyn Future<Output = Option<Candidate>> + Send>>;

static JOB: SpinMutex<Option<Job>> = SpinMutex::new(None);
static JOB_ACTIVE: AtomicBool = AtomicBool::new(false);
static SEARCH: SpinMutex<Option<Search>> = SpinMutex::new(None);
static NEXT_SEARCH_NS: AtomicU64 = AtomicU64::new(0);
static NEXT_PASS_NS: AtomicU64 = AtomicU64::new(0);
static HAS_PENDING_USES: AtomicBool = AtomicBool::new(false);
static TRIED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
/// The guest that asked to leave its card when no prepared program could.
static WITHOUT_PLACE: AtomicU64 = AtomicU64::new(0);
static CHECKED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
static USED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
static INSTALLED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

static REQUEST_NS: AtomicU64 = AtomicU64::new(0);
static STARTED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());

/// A program was added, or it ended.
pub fn look_again() {
    NEXT_SEARCH_NS.store(0, Ordering::Release);
}

/// The guest on this surface holds the card, and the card has no place for a prepared program now.
pub fn note_no_place(surface: u64) {
    WITHOUT_PLACE.store(surface, Ordering::Release);
}

/// CranOS removed the copy of this prepared program or took its card. The program gets another try later.
pub fn try_again(key: &str) {
    for entry in catalog().iter().filter(|entry| memory_name(entry) == key) {
        forget_try(&own_name(entry));
    }
    // The copy for a Temporary start has one name.
    forget_try(key);
}

fn note_card(job: &Job, holds_card: bool) {
    store::change_note(&job.own, |note| note.set_holds_card(job.version, holds_card));
}

/// Somebody controls this computer from another one.
pub fn note_request() {
    REQUEST_NS.store(now_nanos(), Ordering::Relaxed);
}

/// CranOS still ends a program that nobody waits for.
pub fn is_running() -> bool {
    JOB_ACTIVE.load(Ordering::Acquire)
}

/// Ends the program at once. A person does not wait for it.
pub fn abandon() {
    if !JOB_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let job = JOB.lock().take();
    if let Some(mut job) = job {
        stop(&mut job);
        let mut slot = JOB.lock();
        *slot = Some(job);
        JOB_ACTIVE.store(true, Ordering::Release);
    } else {
        JOB_ACTIVE.store(false, Ordering::Release);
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
        (job.entry == *entry || group.as_ref() == Some(&job.key))
            && matches!(job.kind, Kind::Saved)
            && matches!(job.phase, Phase::Starts)
    })?;
    JOB_ACTIVE.store(false, Ordering::Release);
    drop(slot);
    if !crate::zygote_bridge::reveal(job.surface, index, entry) {
        let mut slot = JOB.lock();
        *slot = Some(job);
        JOB_ACTIVE.store(true, Ordering::Release);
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

fn settings(entry: &Entry) -> u32 {
    let mut scratch = String::with_capacity(128);
    if crate::app_registry::shares_home(entry)
        && let Some(host) = entry.group_host()
    {
        return prepare_entry_settings_hash(&host, &mut scratch);
    }
    prepare_entry_settings_hash(entry, &mut scratch)
}

fn drop_changed(key: &str) {
    if !copies::is_prepared(key) {
        return;
    }
    let catalog = catalog();
    let own = catalog.iter().find(|entry| memory_name(entry) == key).map(settings);
    let Some(now) = own.or_else(|| {
        let entry = catalog.iter().find(|entry| temporary_name(entry) == key)?;
        Some(settings(&temporary_entry(entry)))
    }) else {
        return;
    };
    let changed =
        |note: &ProgramNote| note.key == key && note.settings != 0 && note.settings != now;
    if store::with_notes(|notes| notes.iter().any(changed)) {
        crate::session_end::delete_memory(key);
        // The settings are new, so the last try says nothing.
        try_again(key);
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
        HAS_PENDING_USES.store(true, Ordering::Release);
    }
}

/// This program starts now. CranOS uses its home for nothing else.
pub async fn make_way(target: &Entry, key: &str) {
    let same_home = |job: &Job| {
        matches!(job.kind, Kind::Saved)
            && (job.key == key
                || (target.home.is_some() && job.entry.home == target.home)
                || (target.home_dir.is_some() && job.entry.home_dir == target.home_dir))
    };
    loop {
        if !JOB_ACTIVE.load(Ordering::Acquire) {
            break;
        }
        {
            let mut slot = JOB.lock();
            let Some(job) = slot.as_mut().filter(|job| same_home(job)) else {
                break;
            };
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

/// A Temporary start owns the prepared copy of its program. Another one at the same time starts new.
pub struct OneStart(String);

static ONE_STARTS: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

impl OneStart {
    pub fn claim(key: &str) -> Option<Self> {
        drop_changed(key);
        let mut claimed = ONE_STARTS.lock();
        if claimed.iter().any(|other| other == key) {
            return None;
        }
        claimed.push(key.into());
        Some(Self(key.into()))
    }

    /// The copy left the RAM and the disk. CranOS makes the next one.
    pub fn uses_copy(&self, fits: bool) {
        let what = if fits { "uses" } else { "cannot use" };
        crate::kprintln!("[prepare] a Temporary start {what} the copy '{}'", self.0);
        forget_try(&self.0);
        look_again();
    }
}

impl Drop for OneStart {
    fn drop(&mut self) {
        ONE_STARTS.lock().retain(|key| *key != self.0);
    }
}

/// A Temporary start from the copy `key` ended without a picture.
pub fn refuse_copies(key: &str, version: u64) {
    crate::kprintln!("[prepare] '{key}' does not go on from its prepared copy");
    store::change_note(key, |note| (note.version, note.refused) = (version, BUILD));
}

/// A person needs the memory of a program that CranOS prepares. Returns false when nothing is prepared now.
pub fn gives_memory() -> bool {
    if !JOB_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let mut slot = JOB.lock();
    let Some(job) = slot.as_mut() else {
        return false;
    };
    job.wanted = true;
    true
}

/// A person starts a program again without its memory. A prepared copy that ended early does not come back.
pub fn start_fresh(entry: &Entry) {
    let key = memory_name(entry);
    let mut started = STARTED.lock();
    let Some(at) = started.iter().position(|(other, _)| *other == key) else {
        return;
    };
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
    HAS_PENDING_USES.store(true, Ordering::Release);
    look_again();
}

/// Runs in the main loop. `rests_ns`: the time since the last input of the person.
pub fn poll(rests_ns: u64) {
    let now = now_nanos();
    if now < NEXT_PASS_NS.load(Ordering::Relaxed) {
        return;
    }
    NEXT_PASS_NS.store(now + PASS_NS, Ordering::Relaxed);
    let computer =
        look_at_computer(rests_ns.min(now.saturating_sub(REQUEST_NS.load(Ordering::Relaxed))));
    if !computer.works {
        write_uses();
    }
    if crate::session_end::is_active() {
        store::save::cancel_prepared();
    }
    if JOB_ACTIVE.load(Ordering::Acquire) {
        let job = JOB.lock().take();
        if let Some(mut job) = job {
            // The search belongs to the time before this job.
            *SEARCH.lock() = None;
            if watch(&mut job, &computer, now) {
                let mut slot = JOB.lock();
                *slot = Some(job);
                JOB_ACTIVE.store(true, Ordering::Release);
            } else {
                JOB_ACTIVE.store(false, Ordering::Release);
            }
            return;
        }
        JOB_ACTIVE.store(false, Ordering::Release);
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
    let Poll::Ready(found) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        return;
    };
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

async fn next_program() -> Option<Candidate> {
    store::look_now().await;
    let mut found: Vec<(usize, String, String, u64)> = Vec::new();
    let has_place = crate::kept_cards::takes_prepared();
    for (index, entry) in catalog().iter().enumerate() {
        if leaves_home(entry) || !can_prepare(entry) || !gets_card(entry) || live_window::is_in_use(index) {
            continue;
        }
        let (key, own) = (memory_name(entry), own_name(entry));
        drop_changed(&key);
        let Some(image) = image_of(entry).await else {
            continue;
        };
        let version = image.version();
        if TRIED.lock().iter().any(|(tried, of)| *tried == own && *of == version)
            || !store::can_prepare(&key, version)
            || (!has_place && store::with_notes(|notes| {
                notes.iter().any(|note| note.key == own && note.needs_card_place(version))
            }))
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
    });
    let Some(first) = first else {
        return match next_temporary().await {
            Some(candidate) => Some(candidate),
            None => next_clean_start().await,
        };
    };
    let (index, key, own, version) = found.swap_remove(first);
    let entry = catalog().get(index)?.clone();
    Some(Candidate {
        entry,
        index,
        key,
        own,
        version,
        kind: Kind::Saved,
    })
}

/// A program that starts Temporary by default and has no copy for its next start. CranOS keeps no record of the use
/// of such a program, so the order of the catalog counts.
async fn next_temporary() -> Option<Candidate> {
    for (index, own) in catalog().iter().enumerate() {
        let (entry, key) = (temporary_entry(own), temporary_name(own));
        if !leaves_home(own) || !can_prepare(&entry) || entry.share_group.is_some() {
            // The person chose another mode for the program.
            if copies::has_copy(&key) || crate::gpu_bridge::parking::waits_for(&key) {
                crate::session_end::delete_memory(&key);
                crate::gpu_bridge::parking::end(&key);
            }
            forget_try(&key);
            continue;
        }
        drop_changed(&key);
        if crate::gpu_bridge::parking::waits_for(&key) {
            if copies::is_prepared(&key) {
                continue;
            }
            // The copy of this card is gone.
            crate::gpu_bridge::parking::end(&key);
        }
        if !gets_card(&entry) {
            continue;
        }
        let Some(image) = image_of(&entry).await else { continue };
        let version = image.version();
        let is_refused = store::with_notes(|notes| {
            let has_place = crate::kept_cards::takes_prepared();
            let mut own = notes.iter().filter(|note| note.key == key);
            own.any(|note| note.refuses(version, BUILD) || !has_place && note.needs_card_place(version))
        });
        if is_refused
            || TRIED.lock().iter().any(|(tried, of)| *tried == key && *of == version)
            || !store::can_prepare(&key, version)
            || has_copy(&entry, &key, image).await
        {
            continue;
        }
        return Some(Candidate {
            entry: own.clone(),
            index,
            own: key.clone(),
            key,
            version,
            kind: Kind::Temporary,
        });
    }
    None
}

/// The last used program without files from a clean start. Programs with one image and one command have the same
/// files, also when their homes are different.
async fn next_clean_start() -> Option<Candidate> {
    let mut found: Option<(u32, Candidate)> = None;
    for (index, entry) in catalog().iter().enumerate() {
        if !can_start_clean(entry) || !gets_card(entry) {
            continue;
        }
        let own = own_name(entry);
        let used = store::with_notes(|notes| {
            let note = notes.iter().find(|note| note.key == own && note.is_wanted());
            // A person chose this mode for the program. A temporary start leaves no note.
            note.map(|note| note.used).or(leaves_home(entry).then_some(0))
        });
        let Some(used) = used else { continue };
        if found.as_ref().is_some_and(|(other, _)| *other >= used) {
            continue;
        }
        let Some(image) = image_of(entry).await else { continue };
        let version = image.version();
        let program = container_key(entry);
        let clean = clean_name(&program, version);
        let key = clean_key(&program);
        if !crate::compiled_shaders::needs(&clean)
            || TRIED.lock().iter().any(|(tried, of)| *tried == key && *of == version)
            || store::with_notes(|notes| {
                notes.iter().any(|note| note.key == key && note.refuses(version, BUILD))
            })
        {
            continue;
        }
        let candidate = Candidate {
            entry: entry.clone(),
            index,
            own: key.clone(),
            key,
            version,
            kind: Kind::Clean(clean),
        };
        found = Some((used, candidate));
        cranos_runtime::checkpoint().await;
    }
    found.map(|(_, candidate)| candidate)
}

/// The name of the notes about the clean starts of a program.
fn clean_key(program: &str) -> String {
    let mut key = String::with_capacity(6 + program.len());
    key.push_str("clean:");
    key.push_str(program);
    key
}

async fn image_of(entry: &Entry) -> Option<SnapshotImage> {
    let disk = entry.disk();
    let image = crate::read_later::read_later(|| {
        crate::svm_mmio::GuestDiskFile::open(&disk)
            .ok()
            .and_then(|mut file| file.snapshot_image())
    });
    image.await.filter(|image| image.has_identity())
}

fn leaves_home(entry: &Entry) -> bool {
    entry.has_persistent_home() && crate::system_config::default_temporary(entry)
}

fn can_prepare(entry: &Entry) -> bool {
    entry.keep_memory
        && entry.mounts.is_empty()
        && entry.program() != "zygote"
        && !entry.vrbus
        && entry.vr_grant.is_none()
        && entry.render != Some(Backend::DirectGpu)
}

fn gets_card(entry: &Entry) -> bool {
    entry.render != Some(Backend::Venus) || crate::gpu_bridge::free_client_places() >= START_PLACES
}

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
            Ok(mut volume) => volume
                .read_fingerprint()
                .await
                .is_none_or(|now| now == number),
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

fn start(
    Candidate {
        entry,
        index,
        key,
        own,
        version,
        kind,
    }: Candidate,
    now: u64,
) {
    // The list of programs can be another one now.
    if catalog().get(index) != Some(&entry) {
        return;
    }
    TRIED.lock().push((own.clone(), version));
    let (target, session, how) = match &kind {
        Kind::Saved => (entry.clone(), Session::Saved, ""),
        Kind::Temporary => (temporary_entry(&entry), Session::NextTemporary, " for its next Temporary start"),
        Kind::Clean(_) => (clean_entry(&entry), Session::Clean, " and with an empty home"),
    };
    let guest = crate::tools::prepare_guest(index, target, session);
    match guest {
        Ok((instance, surface)) => {
            crate::kprintln!("[prepare] '{}' starts without a window{how}", entry.label);
            let mut slot = JOB.lock();
            *slot = Some(Job {
                entry,
                key,
                own,
                version,
                instance,
                surface,
                began_ns: now,
                kind,
                pictures: Pictures::default(),
                wanted: false,
                still: false,
                phase: Phase::Starts,
            });
            JOB_ACTIVE.store(true, Ordering::Release);
        }
        Err(reason) => crate::kprintln!("[prepare] '{}' cannot start: {reason}", entry.label),
    }
}

fn watch(job: &mut Job, computer: &Computer, now: u64) -> bool {
    let Some(count) = live_window::hidden_pictures(job.surface) else {
        finish(job, now);
        return false;
    };
    let label = &job.entry.label;
    match &mut job.phase {
        Phase::Starts => {
            let needed = job.wanted
                || match job.kind {
                    Kind::Saved => leaves_home(&job.entry),
                    Kind::Temporary => !leaves_home(&job.entry),
                    Kind::Clean(_) => false,
                }
                || !catalog().contains(&job.entry)
                || crate::session_end::is_active()
                || crate::app_installer::is_installing()
                || crate::file_ops::is_busy()
                || computer.free_places == 0
                || job.entry.render == Some(Backend::Venus)
                    && crate::gpu_bridge::free_client_places() == 0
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
                Look::Complete => match job.kind.clone() {
                    Kind::Clean(clean) => {
                        crate::kprintln!("[prepare] the clean start of '{label}' is complete");
                        crate::compiled_shaders::keep_clean(clean);
                        end(job);
                    }
                    Kind::Saved | Kind::Temporary => save(job, now),
                },
            }
        }
        Phase::Saves(wait) => {
            if wait.update(now, home_mark::save_order(job.surface)) == Step::Quit {
                if WITHOUT_PLACE.load(Ordering::Acquire) == job.surface {
                    crate::kprintln!("[prepare] '{label}' finds no place on the graphics card now");
                    note_card(job, true);
                    forget_try(&job.own);
                    end(job);
                } else {
                    crate::kprintln!("[prepare] '{label}' cannot be kept");
                    refuse(job);
                }
            }
        }
        Phase::Ends { until_ns } if now >= *until_ns => {
            home_mark::write_files(job.surface);
            job.phase = Phase::Writes {
                until_ns: now + END_NS,
            };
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
        crate::kprintln!(
            "[prepare] CranOS cannot keep the memory of '{}'",
            job.entry.label
        );
        refuse(job);
    } else if home_mark::can_keep(job.surface) && home_mark::save(job.surface, true) {
        job.phase = Phase::Saves(CloseWait::new(now, home_mark::wait_ns()));
    } else {
        // This says nothing about the program.
        end(job);
    }
}

fn refuse(job: &mut Job) {
    let version = job.version;
    store::change_note(&job.own, |note| {
        (note.version, note.refused) = (version, BUILD)
    });
    end(job);
}

fn end(job: &mut Job) {
    wake(job);
    let ends_itself = match job.kind {
        Kind::Saved => job.entry.has_persistent_home(),
        Kind::Temporary => false,
        Kind::Clean(_) => true,
    };
    if !ends_itself || !live_window::end_hidden(job.surface) {
        stop(job);
        return;
    }
    job.phase = Phase::Ends {
        until_ns: now_nanos() + END_NS,
    };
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
        crate::kprintln!(
            "[prepare] '{}' ended before its picture was complete",
            job.entry.label
        );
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
    note_card(job, snap.is_prepared_with_card());
    crate::kprintln!(
        "[prepare] '{label}' is ready after {} ms ({} MiB)",
        now.saturating_sub(job.began_ns) / 1_000_000,
        snap.chunk_frames.len() * 2,
    );
    let settings = match job.kind {
        Kind::Temporary => settings(&temporary_entry(&job.entry)),
        _ => settings(&job.entry),
    };
    store::change_note(&job.key, |note| note.settings = settings);
}

fn forget_try(key: &str) {
    TRIED.lock().retain(|(tried, _)| tried != key);
}

fn write_uses() {
    if !HAS_PENDING_USES.load(Ordering::Acquire) || !store::is_open() {
        return;
    }
    HAS_PENDING_USES.store(false, Ordering::SeqCst);
    let (used, installed) = (
        core::mem::take(&mut *USED.lock()),
        core::mem::take(&mut *INSTALLED.lock()),
    );
    if used.is_empty() && installed.is_empty() {
        return;
    }
    store::change_notes(|notes| {
        installed
            .iter()
            .for_each(|key| change(notes, key, |note| note.installed = true));
        used.iter().for_each(|key| use_now(notes, key));
    });
}
