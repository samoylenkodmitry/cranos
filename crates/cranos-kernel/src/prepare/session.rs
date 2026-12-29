use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_zim_config_hotpath::{
    PrepareJobView, write_prepare_now_prefix, write_prepare_tried_suffix,
};
use cranos_runtime::linux_app::Entry;

use crate::cpu::now_nanos;
use crate::live_window::{self, catalog};
use crate::session_end::{memory_name, own_name};
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;

use super::lifecycle::stop;
use super::state::{
    BUILD, EARLY_NS, HAS_PENDING_USES, INSTALLED, JOB, JOB_ACTIVE, Job, Kind, NEXT_SEARCH_NS,
    ONE_STARTS, Phase, REQUEST_NS, STARTED, TRIED, USED, WITHOUT_PLACE, drop_changed, forget_try,
};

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
