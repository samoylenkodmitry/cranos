use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::installer::{
    ExitDecision, InstallStage, StorageWait, StorageWaitStep, unpack_progress,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{write_prefixed_str_into, write_wrapped_str_into};

use crate::net::HttpClient;

use super::super::http::answer;
use super::super::install::{start_builder, start_install};
use super::super::state::{
    BUILDER_ABORTED_JOB, BUILDER_JOB, BUILDER_PROGRESS, Done, INSTALL_ACTIVE, INSTALL_POLL_PENDING,
    ReadOutcome, STATE, WORK, sync_install_flags,
};
use super::publish::finish_install;
use super::receipt::remove_install_folders;

/// Returns `true` when an active install's displayed stage, count, or elapsed second changed.
pub fn poll_progress_ui_tick(now_ns: u64) -> bool {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let mut st = STATE.lock();
    let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
        let waits = st
            .storage_wait
            .as_ref()
            .map(|w| (w.job_id, InstallStage::StartingStorage, w.started_ns));
        let reads = || {
            st.reads
                .as_ref()
                .map(|r| (r.job_id, InstallStage::Starting, r.started_ns))
        };
        let tick = waits
            .or_else(reads)
            .map_or((0, 0, 0, 0), |(job_id, stage, started_ns)| {
                (
                    job_id,
                    stage as u8,
                    0,
                    now_ns.saturating_sub(started_ns) / 1_000_000_000,
                )
            });
        return core::mem::replace(&mut st.last_ui_tick, tick) != tick;
    };
    if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
        st.lifecycle.update_progress(job_id, stage, count);
    }
    let Some(job) = st.lifecycle.active() else {
        return false;
    };
    let elapsed_secs = now_ns.saturating_sub(job.started_ns) / 1_000_000_000;
    let tick = (job.job_id, job.stage as u8, job.item_count, elapsed_secs);
    if st.last_ui_tick != tick {
        st.last_ui_tick = tick;
        true
    } else {
        false
    }
}

fn show_start(started: Result<String, String>, client: Option<HttpClient>) -> Option<String> {
    if let Some(client) = client {
        answer(client, started);
        return None;
    }
    Some(started.unwrap_or_else(|error| {
        let mut st = STATE.lock();
        st.search.status = String::new();
        st.search.error = Some(error.clone());
        error
    }))
}

/// Goes on with the install: the storage service, the look at the images, the builder guest and the end.
/// The end either discards a cancelled build, also with a result of the builder, or moves the new image
/// into place and updates `LINUX.CFG` and the launcher. Returns a message for the person.
pub fn poll_install_completion() -> Option<String> {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return None;
    }
    let ready = crate::storage_bridge::is_service_ready();
    let running = crate::tools::is_storage_service_running();
    let step = {
        let mut st = STATE.lock();
        let step = StorageWait::step(
            &mut st.storage_wait,
            ready,
            running,
            crate::cpu::now_nanos(),
        );
        sync_install_flags(&st);
        step
    };
    let started = match step {
        StorageWaitStep::Wait => None,
        StorageWaitStep::Install(opts) => start_install(opts, None).transpose(),
        StorageWaitStep::Failed(error) => Some(Err(error)),
    };
    if let Some(started) = started {
        if started.is_err() {
            STATE.lock().target.install_ended();
        }
        return show_start(started, None);
    }
    let mut work = WORK.lock();
    if work.is_running() {
        let done = work.poll()?;
        drop(work);
        return match done {
            Done::Read(read) => {
                let ReadOutcome { opts, plan, images } = *read;
                let client = {
                    let mut st = STATE.lock();
                    let client = st.reads.take().and_then(|reads| reads.client);
                    sync_install_flags(&st);
                    client
                };
                show_start(
                    images.and_then(|images| start_builder(opts, plan, images)),
                    client,
                )
            }
            Done::Ended {
                job_id,
                message,
                error,
            } => {
                let mut st = STATE.lock();
                let _ = st.lifecycle.finish_cleanup(job_id);
                st.target.install_ended();
                st.target_cache = None;
                st.search.status = message.clone();
                st.search.error = error;
                sync_install_flags(&st);
                Some(match &st.search.error {
                    Some(error) => {
                        let mut out = String::with_capacity(16 + error.len());
                        write_prefixed_str_into(&mut out, "Install failed: ", error);
                        out
                    }
                    None => message,
                })
            }
        };
    }
    let decision = {
        let mut st = STATE.lock();
        let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
            let idle =
                st.storage_wait.is_none() && st.reads.is_none() && st.last_ui_tick == (0, 0, 0, 0);
            if idle {
                INSTALL_ACTIVE.store(false, Ordering::Release);
                INSTALL_POLL_PENDING.store(false, Ordering::Release);
            }
            return None;
        };
        let running = BUILDER_JOB.load(Ordering::Acquire) == job_id;
        if running {
            let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
            st.lifecycle.update_progress(job_id, stage, count);
        }
        let aborted = BUILDER_ABORTED_JOB.load(Ordering::Acquire) == job_id;
        st.lifecycle.poll_exit(running, aborted)
    };
    match decision {
        ExitDecision::Wait => {}
        ExitDecision::CleanUpCancelled {
            job_id,
            package,
            payload,
        } => work.start(async move {
            remove_install_folders(&payload.out_vol).await;
            let mut message = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut message, "Cancelled install of '", &package, "'");
            Done::Ended {
                job_id,
                message,
                error: None,
            }
        }),
        ExitDecision::Publish { job_id, payload } => work.start(async move {
            let result = finish_install(&payload).await;
            remove_install_folders(&payload.out_vol).await;
            let (message, error) = match result {
                Ok(message) => (message, None),
                Err(error) => {
                    let mut msg = String::with_capacity(24 + payload.opts.package.len());
                    write_wrapped_str_into(
                        &mut msg,
                        "Install failed for '",
                        &payload.opts.package,
                        "'",
                    );
                    (msg, Some(error))
                }
            };
            Done::Ended {
                job_id,
                message,
                error,
            }
        }),
    }
    None
}
