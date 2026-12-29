use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::file_ops::rules::Access;
use cranos_runtime::file_ops::{self as ops, Change, Place, Progress};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::write_file_ops_service_start_err_into;
use cranos_runtime::time_zone::DateTime;
use cranos_runtime::xapian_hwid_hotpath::write_iso_datetime_into;

use crate::ext4::FsDirEntry;
use crate::storage_bridge as bridge;

use super::live::Live;
use super::policy::{access, closed_text};
use super::state::{
    ACTIVE, CHANGE_JOB, Known, LOOK_JOB, Look, MAX_REPORTS, MAX_WAITING, Outcome, PROGRESS, Report,
    Running, STOP, Step, WORK,
};

async fn work(change: Change) -> Outcome {
    let live = Live::new(true);
    // An older look at the disk does not decide here. The change looks again.
    if let Access::Closed(why) = access(change.vol()) {
        return Err(closed_text(change.vol(), why));
    }
    for vol in change.volumes() {
        bridge::ensure_ready_for(vol).await.map_err(|why| {
            let mut msg = String::with_capacity(32 + why.len());
            write_file_ops_service_start_err_into(&mut msg, &why);
            msg
        })?;
    }
    // The first look at the volume in this change checks the running service again.
    ops::run(&live, &change).await
}

async fn look(folder: Place, entries: bool) -> Option<Look> {
    let vol = folder.vol();
    let (generation, _) = bridge::active_service_vol(vol)?;
    let live = Live::new(false);
    let survey = ops::look(&live, vol).await;
    if bridge::active_service_vol(vol).is_some_and(|(now, _)| now == generation) {
        let mut work = WORK.lock();
        work.known.retain(|known| known.vol != vol);
        work.known.push(Known {
            vol: vol.into(),
            generation,
            survey,
        });
    }
    let entries = if entries {
        let found = ops::list(&live, &folder).await.map(|found| {
            let mut entries = Vec::with_capacity(found.len());
            for entry in found {
                if !crate::wifi::is_restricted_secret_path(&entry.name) {
                    entries.push(FsDirEntry {
                        name: entry.name,
                        inode: 0,
                        is_dir: entry.is_dir,
                        size: entry.size,
                    });
                }
            }
            crate::desktop::sort_dir_entries(&mut entries);
            entries
        });
        Some(found)
    } else {
        None
    };
    Some(Look { folder, entries })
}

/// Puts a change into the queue. Returns its number.
pub fn start(change: Change) -> Result<u64, String> {
    crate::session_end::may_start()?;
    let mut work = WORK.lock();
    if work.waiting.len() >= MAX_WAITING {
        return Err("Wait for the other changes first.".into());
    }
    let id = cranos_runtime::lifecycle::allocate_id();
    work.waiting.push_back((id, change));
    ACTIVE.store(true, Ordering::Release);
    Ok(id)
}

/// Asks the running change to stop after its present step.
pub fn stop() {
    STOP.store(true, Ordering::Release);
}

/// Stops the running change and every change that waits.
pub fn stop_all() {
    let mut work = WORK.lock();
    let mut waiting = core::mem::take(&mut work.waiting);
    if !waiting.is_empty() {
        work.stopped.append(&mut waiting);
        ACTIVE.store(true, Ordering::Release);
    }
    drop(work);
    stop();
}

/// True while a change runs or waits. A stopped copy runs until its unfinished files are gone.
pub fn is_busy() -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let work = WORK.lock();
    work.running.is_some() || !work.waiting.is_empty()
}

/// Asks for a look at a folder. The last question wins.
pub fn ask_look(folder: Place, entries: bool) {
    let mut work = WORK.lock();
    let entries = entries
        || work
            .look_next
            .as_ref()
            .is_some_and(|(next, entries)| *entries && *next == folder);
    work.look_next = Some((folder, entries));
    ACTIVE.store(true, Ordering::Release);
}

/// True when the service holds the volume and nobody looked at it yet.
pub fn wants_look(vol: &str) -> bool {
    let Some((generation, _)) = bridge::active_service_vol(vol) else {
        return false;
    };
    let work = WORK.lock();
    work.looking.is_none()
        && work.look_next.is_none()
        && !work
            .known
            .iter()
            .any(|known| known.vol == vol && known.generation == generation)
}

/// Forgets a look that failed or that closed the volume, so the next one can open it.
pub fn look_again(vol: &str) {
    WORK.lock()
        .known
        .retain(|known| known.vol != vol || known.survey.is_ok());
}

pub fn running() -> Option<Running> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let work = WORK.lock();
    let (id, change, _) = work.running.as_ref()?;
    Some(Running {
        id: *id,
        doing: change.doing(),
        progress: PROGRESS.lock().clone(),
    })
}

pub fn poll() -> Step {
    if !ACTIVE.load(Ordering::Acquire) {
        return Step {
            busy: false,
            ended: None,
            look: None,
        };
    }
    let next = {
        let mut work = WORK.lock();
        if work.running.is_none() {
            work.waiting.pop_front()
        } else {
            None
        }
    };
    if let Some((id, change)) = next {
        STOP.store(false, Ordering::Release);
        *PROGRESS.lock() = Progress::default();
        let job = change.clone();
        let started = CHANGE_JOB.lock().start(|| (id, self::work(job)));
        if let Ok(receipt) = started {
            WORK.lock().running = Some((id, change, receipt));
        }
    }
    let next = {
        let mut work = WORK.lock();
        if work.looking.is_none() {
            work.look_next.take()
        } else {
            None
        }
    };
    if let Some((folder, entries)) = next {
        let id = cranos_runtime::lifecycle::allocate_id();
        let started = LOOK_JOB.lock().start(|| (id, look(folder, entries)));
        WORK.lock().looking = started.ok();
    }

    // The jobs lock WORK, so nothing holds it during their steps.
    CHANGE_JOB.lock().tick(crate::cpu::now_nanos);
    LOOK_JOB.lock().tick(crate::cpu::now_nanos);

    let mut work = WORK.lock();
    let result = work
        .running
        .as_ref()
        .and_then(|(_, _, receipt)| receipt.result().cloned());
    let ended = match result {
        Some(result) => work
            .running
            .take()
            .map(|(id, change, _)| Report { id, change, result }),
        None => work.stopped.pop_front().map(|(id, change)| Report {
            id,
            change,
            result: Err("Stopped".into()),
        }),
    };
    if let Some(report) = &ended {
        if work.reports.len() >= MAX_REPORTS {
            work.reports.pop_front();
        }
        work.reports.push_back(report.clone());
    }
    let look = work
        .looking
        .as_ref()
        .and_then(|receipt| receipt.result().cloned());
    if look.is_some() {
        work.looking = None;
    }
    let busy = work.running.is_some()
        || work.looking.is_some()
        || !work.waiting.is_empty()
        || !work.stopped.is_empty();
    ACTIVE.store(busy || work.look_next.is_some(), Ordering::Release);
    Step {
        busy,
        ended,
        look: look.flatten(),
    }
}

/// Local time for the Trash, as other Linux desktops write it.
pub fn date() -> String {
    let now = crate::local_time::now().unwrap_or_else(|| DateTime::from_unix(0));
    let mut out = String::with_capacity(19);
    write_iso_datetime_into(now, &mut out);
    out
}
