use alloc::boxed::Box;
use core::sync::atomic::Ordering;
use core::task::{Context, Poll, Waker};

use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;
use cranos_runtime::prepare::{Computer, Look, Pictures, Signs, clean_entry, temporary_entry};
use cranos_runtime::render::Backend;

use crate::cpu::now_nanos;
use crate::home_mark;
use crate::live_window::{self, catalog};
use crate::svm::Session;
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;

use super::search::next_program;
use super::session::look_again;
use super::state::{
    BUILD, Candidate, END_NS, JOB, JOB_ACTIVE, Job, Kind, LEAST_BYTES, NEXT_PASS_NS,
    NEXT_SEARCH_NS, PASS_NS, Phase, REQUEST_NS, SEARCH, SEARCH_NS, TRIED, WITHOUT_PLACE,
    forget_try, leaves_home, look_at_computer, note_card, settings, write_uses,
};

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
        Kind::Temporary => (
            temporary_entry(&entry),
            Session::NextTemporary,
            " for its next Temporary start",
        ),
        Kind::Clean(_) => (
            clean_entry(&entry),
            Session::Clean,
            " and with an empty home",
        ),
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

pub(super) fn stop(job: &mut Job) {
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
