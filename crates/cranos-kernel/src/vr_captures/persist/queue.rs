use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureTarget, PendingCapture, choose_capture_target,
};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::join_slash_into;
use cranos_runtime::work_state::SaveToken;

use crate::net::HttpClient;
use crate::read_later::Look;
use crate::{cpu, fat32, kprintln};

use super::super::store::{lock, set_storage_root, storage_root, store_lock, unique_name};
use super::notify::{Then, answer_all, tell};

const MAX_COLLISION_RETRIES: u8 = 32;

enum Step {
    New,
    // The search for the volume.
    Search(Look<Result<CaptureTarget, &'static str>>),
    // The writer of the volume has the file. The number belongs to [`fat32::result`].
    Write(u64, CaptureTarget),
}

// A capture on its way to the disk.
struct Job {
    name: String,
    kind: &'static str,
    bytes: Arc<Vec<u8>>,
    save_token: SaveToken,
    collision_retries: u8,
    then: Then,
    step: Step,
}

fn start_write(
    name: &str,
    bytes: &Arc<Vec<u8>>,
    target: &mut CaptureTarget,
) -> Result<u64, &'static str> {
    join_slash_into(&mut target.full_path, &target.full_dir, name);
    fat32::save_new(
        &target.full_path,
        Arc::clone(bytes),
        target.min_free_reserve,
    )
}

impl Job {
    // Gives the file to the writer of the volume.
    fn write(&mut self, mut target: CaptureTarget) -> Result<Option<String>, &'static str> {
        let number = start_write(&self.name, &self.bytes, &mut target)?;
        self.step = Step::Write(number, target);
        Ok(None)
    }
}

static JOBS: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());

fn add_job(pending: PendingCapture, then: Then) {
    lock(&JOBS).push_back(Job {
        name: pending.name,
        kind: pending.kind,
        bytes: pending.bytes,
        save_token: pending.token,
        collision_retries: 0,
        then,
        step: Step::New,
    });
}

/// Some captures are not on the disk yet.
pub fn is_saving() -> bool {
    !lock(&JOBS).is_empty()
}

/// Keeps a finished picture or recording in the memory and gives it to the disk in the background. The
/// person gets the result later, see [`Then`]. A capture that no disk takes stays in the memory. Returns
/// its name.
pub fn save_capture(
    prefix: &str,
    ext: &str,
    content_type: &'static str,
    kind: &'static str,
    bytes: Vec<u8>,
    then: Then,
) -> Result<String, String> {
    let created_ns = cpu::now_nanos();
    let mut st = store_lock();
    let name = st.alloc_unique_name(|seq| unique_name(prefix, ext, seq));
    let pending = st.stage_capture(name.clone(), content_type, kind, bytes, created_ns)?;
    drop(st);
    add_job(pending, then);
    Ok(name)
}

async fn find_target(
    name: String,
    kind: &'static str,
    size: usize,
) -> Result<CaptureTarget, &'static str> {
    let sizes = fat32::sizes_later().await;
    set_storage_root(storage_root(&sizes));
    choose_capture_target(&sizes.data, sizes.esp_free, kind, &name, size as u64)
}

/// Works on the first capture on its way to the disk. Returns `true` while there is one.
pub fn poll() -> bool {
    let mut jobs = lock(&JOBS);
    let Some(job) = jobs.front_mut() else {
        return false;
    };
    let result = match &mut job.step {
        Step::New => {
            let mut look = Look::new();
            look.start(find_target(job.name.clone(), job.kind, job.bytes.len()));
            job.step = Step::Search(look);
            return true;
        }
        Step::Search(look) => match look.poll() {
            None => return true,
            Some(Ok(target)) => job.write(target).map_err(|why| (false, why)),
            Some(Err(why)) => Err((true, why)),
        },
        Step::Write(number, target) => match fat32::result(*number) {
            None => return true,
            Some(Ok(())) => Ok(Some(core::mem::take(&mut target.full_path))),
            // A clock that went back can give the name of an older picture.
            Some(Err(fat32::EXISTS)) => {
                if job.collision_retries >= MAX_COLLISION_RETRIES {
                    Err((false, fat32::EXISTS))
                } else {
                    match store_lock().rename_on_collision(&job.name) {
                        Ok(renamed) => {
                            job.name = renamed;
                            job.collision_retries = job.collision_retries.saturating_add(1);
                            match start_write(&job.name, &job.bytes, target) {
                                Ok(next_number) => {
                                    *number = next_number;
                                    Ok(None)
                                }
                                Err(why) => Err((false, why)),
                            }
                        }
                        Err(why) => Err((false, why)),
                    }
                }
            }
            Some(Err(why)) => Err((false, why)),
        },
    };
    let outcome = match result {
        Ok(None) => return true,
        Ok(Some(path)) => CaptureSaveOutcome::Durable(path),
        Err((true, why)) => CaptureSaveOutcome::Volatile(String::from(why)),
        Err((false, why)) => CaptureSaveOutcome::Failed(String::from(why)),
    };
    let Some(Job {
        name,
        bytes,
        save_token,
        then,
        ..
    }) = jobs.pop_front()
    else {
        return false;
    };
    let last_try = match then {
        Then::AnswerAll(client) => !jobs.iter().any(|job| {
            matches!(
                job.then,
                Then::AnswerAll(other) if other.conn_idx == client.conn_idx && other.token == client.token
            )
        }),
        _ => false,
    };
    drop(jobs);
    let saved = store_lock().complete_save(&name, save_token, outcome);
    if let Some(ref path) = saved.persisted_path {
        kprintln!("[vr] persisted capture: {path} ({} B)", bytes.len());
    } else if let Some(ref why) = saved.persist_error {
        kprintln!(
            "[vr] capture kept in RAM only ({why}): {} ({} B)",
            saved.name,
            bytes.len()
        );
    }
    tell(saved, then, last_try);
    true
}

/// Waits for the captures. The desktop stands still for this time. Returns false when some of them are
/// still not on the disk.
pub fn finish(limit_ns: u64) -> bool {
    let end = cpu::now_nanos() + limit_ns;
    while poll() {
        if cpu::now_nanos() >= end {
            return false;
        }
        crate::nvme::background::poll();
        fat32::poll();
    }
    true
}

pub(in super::super) fn retry_unsaved_with(then: Then) -> usize {
    let unsaved = store_lock().begin_retries();
    let count = unsaved.len();
    for pending in unsaved {
        add_job(pending, then);
    }
    count
}

/// Tries all captures again that are only in the memory. The answer comes after the last one.
pub fn retry_unsaved(client: HttpClient) {
    if retry_unsaved_with(Then::AnswerAll(client)) == 0 {
        answer_all(client, (0, 0));
    }
}
