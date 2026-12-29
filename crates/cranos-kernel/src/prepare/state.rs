use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::close_wait::CloseWait;
use cranos_runtime::kernel_zim_config_hotpath::prepare_entry_settings_hash;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::prepare::{Computer, Pictures, START_PLACES, temporary_entry};
use cranos_runtime::program_note::{ProgramNote, change, use_now};
use cranos_runtime::render::Backend;

use crate::live_window::{self, catalog};
use crate::session_end::{memory_name, temporary_name};
use crate::sync::SpinMutex;
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;

use super::session::try_again;

pub(super) const SECOND: u64 = 1_000_000_000;
pub(super) const PASS_NS: u64 = SECOND / 20;
pub(super) const SEARCH_NS: u64 = 300 * SECOND;
pub(super) const END_NS: u64 = 5 * SECOND;
pub(super) const LEAST_BYTES: u64 = 1 << 30;
pub(super) const EARLY_NS: u64 = 60 * SECOND;
pub(super) const BUILD: u32 = (crate::local_time::BUILT / 60) as u32;

pub(super) enum Phase {
    Starts,
    Saves(CloseWait),
    Ends { until_ns: u64 },
    Writes { until_ns: u64 },
}

pub(super) struct Job {
    pub(super) entry: Entry,
    pub(super) key: String,
    pub(super) own: String,
    pub(super) version: u64,
    pub(super) instance: u64,
    pub(super) surface: u64,
    pub(super) began_ns: u64,
    pub(super) kind: Kind,
    pub(super) pictures: Pictures,
    pub(super) wanted: bool,
    pub(super) still: bool,
    pub(super) phase: Phase,
}

pub(super) struct Candidate {
    pub(super) entry: Entry,
    pub(super) index: usize,
    pub(super) key: String,
    pub(super) own: String,
    pub(super) version: u64,
    pub(super) kind: Kind,
}

#[derive(Clone)]
pub(super) enum Kind {
    // A copy of the program with its own home.
    Saved,
    // A copy for the next Temporary start.
    Temporary,
    // A start for the files of the graphics driver. They get this name.
    Clean(String),
}

pub(super) type Search = Pin<Box<dyn Future<Output = Option<Candidate>> + Send>>;

pub(super) static JOB: SpinMutex<Option<Job>> = SpinMutex::new(None);
pub(super) static JOB_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static SEARCH: SpinMutex<Option<Search>> = SpinMutex::new(None);
pub(super) static NEXT_SEARCH_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static NEXT_PASS_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static HAS_PENDING_USES: AtomicBool = AtomicBool::new(false);
pub(super) static TRIED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
// The guest that asked to leave its card when no prepared program could.
pub(super) static WITHOUT_PLACE: AtomicU64 = AtomicU64::new(0);
pub(super) static CHECKED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
pub(super) static USED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());
pub(super) static INSTALLED: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

pub(super) static REQUEST_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static STARTED: SpinMutex<Vec<(String, u64)>> = SpinMutex::new(Vec::new());
pub(super) static ONE_STARTS: SpinMutex<Vec<String>> = SpinMutex::new(Vec::new());

pub(super) fn note_card(job: &Job, holds_card: bool) {
    store::change_note(&job.own, |note| {
        note.set_holds_card(job.version, holds_card)
    });
}

pub(super) fn settings(entry: &Entry) -> u32 {
    let mut scratch = String::with_capacity(128);
    if crate::app_registry::shares_home(entry)
        && let Some(host) = entry.group_host()
    {
        return prepare_entry_settings_hash(&host, &mut scratch);
    }
    prepare_entry_settings_hash(entry, &mut scratch)
}

pub(super) fn drop_changed(key: &str) {
    if !copies::is_prepared(key) {
        return;
    }
    let catalog = catalog();
    let own = catalog
        .iter()
        .find(|entry| memory_name(entry) == key)
        .map(settings);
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

pub(super) fn look_at_computer(rests_ns: u64) -> Computer {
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

pub(super) fn leaves_home(entry: &Entry) -> bool {
    entry.has_persistent_home() && crate::system_config::default_temporary(entry)
}

pub(super) fn can_prepare(entry: &Entry) -> bool {
    entry.keep_memory
        && entry.mounts.is_empty()
        && entry.program() != "zygote"
        && !entry.vrbus
        && entry.vr_grant.is_none()
        && entry.render != Some(Backend::DirectGpu)
}

pub(super) fn gets_card(entry: &Entry) -> bool {
    entry.render != Some(Backend::Venus) || crate::gpu_bridge::free_client_places() >= START_PLACES
}

pub(super) fn forget_try(key: &str) {
    TRIED.lock().retain(|(tried, _)| tried != key);
}

pub(super) fn write_uses() {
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
