use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureTarget, PendingCapture, SavedCaptureNote, choose_capture_target,
};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::join_slash_into;
use cranos_runtime::vr_host_hotpath::{write_capture_answer_json, write_capture_retry_all_json};
use cranos_runtime::work_state::SaveToken;
use cranvr_proto::message::CaptureKind;
use cranvr_proto::wire::Codec;

use crate::net::HttpClient;
use crate::read_later::Look;
use crate::{cpu, fat32, fb, kprintln};

use super::media::{
    ActiveMp4Recording, RecordingTarget, cut_desktop_polygon, encode_desktop_screenshot_png,
};
use super::store::{
    active_storage_root, lock, set_storage_root, storage_root, store_lock, unique_name,
};

const MAX_COLLISION_RETRIES: u8 = 32;

type SavedCapture = SavedCaptureNote;
type AnswerAllEntry = ((usize, u64), (usize, usize));

/// What happens when the disk has a capture or refuses it.
#[derive(Clone, Copy, Debug)]
pub enum Then {
    /// The desktop shows a message that begins with this text.
    Toast(&'static str),
    /// The headset shows it, see [`take_headset_note`].
    Headset(CaptureKind, &'static str),
    /// The answer to a remote request that asked for this picture (`verb` is `"Saved"` or `"Synced"`).
    Answer(HttpClient, &'static str),
    /// The answer to a remote request that tries all captures in the memory again.
    AnswerAll(HttpClient),
    Nothing,
}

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
static HEADSET_NOTES: Mutex<VecDeque<(CaptureKind, String)>> = Mutex::new(VecDeque::new());

// Per-client results of remote requests in [`Then::AnswerAll`]: `(persisted, failed)`.
static TRIED: Mutex<Vec<AnswerAllEntry>> = Mutex::new(Vec::new());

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

fn tell(saved: SavedCapture, then: Then, last_try: bool) {
    match then {
        Then::Toast(verb) => crate::cranpose_services_host::show_toast(saved.user_note(verb)),
        Then::Headset(kind, verb) => lock(&HEADSET_NOTES).push_back((kind, saved.user_note(verb))),
        Then::Answer(client, verb) => {
            let mut body = String::with_capacity(256 + saved.name.len() * 2);
            write_capture_answer_json(&mut body, &saved, verb);
            client.answer(&body);
        }
        Then::AnswerAll(client) => {
            let key = (client.conn_idx, client.token);
            let counts = {
                let mut tried = lock(&TRIED);
                let pos = match tried.iter().position(|&(k, _)| k == key) {
                    Some(i) => i,
                    None => {
                        tried.push((key, (0, 0)));
                        tried.len() - 1
                    }
                };
                if saved.persisted_path.is_some() {
                    tried[pos].1.0 += 1;
                } else {
                    tried[pos].1.1 += 1;
                }
                if last_try {
                    tried.swap_remove(pos).1
                } else {
                    return;
                }
            };
            answer_all(client, counts);
        }
        Then::Nothing => {}
    }
}

fn answer_all(client: HttpClient, (persisted, failed): (usize, usize)) {
    let root = active_storage_root();
    let mut body = String::with_capacity(128 + root.as_deref().map_or(0, str::len));
    write_capture_retry_all_json(&mut body, persisted, failed, root.as_deref());
    client.answer(&body);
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

/// The next result for the headset.
pub fn take_headset_note() -> Option<(CaptureKind, String)> {
    lock(&HEADSET_NOTES).pop_front()
}

pub(super) fn retry_unsaved_with(then: Then) -> usize {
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

/// Takes a picture of the desktop and gives it to the disk in the background. See [`save_capture`].
pub fn capture_desktop_screenshot(prefix: &str, then: Then) -> Result<String, String> {
    let (w, h, stride, fmt, pixels) = fb::snapshot_shadow_bytes()
        .ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let png = encode_desktop_screenshot_png(w, h, stride, fmt, &pixels)?;
    save_capture(prefix, "png", "image/png", "screenshot", png, then)
}

/// Cuts a polygon region from the live desktop framebuffer into a transparent PNG and saves it
/// under `Pictures/Screenshots` in the background.
pub fn capture_desktop_cutout(polygon_uv: &[[f32; 2]], then: Then) -> Result<String, String> {
    let (w, h, stride, fmt, pixels) = fb::snapshot_shadow_bytes()
        .ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let out = cut_desktop_polygon(w, h, stride, fmt, &pixels, polygon_uv)?;
    save_capture("cranvr-cutout", "png", "image/png", "cutout", out.png, then)
}

/// Muxes a deterministic minimal H.264 + 48 kHz stereo PCM clip through [`ActiveMp4Recording`]
/// and persists the resulting MP4 under `Videos/Recordings` in the background.
pub fn capture_sample_mp4_recording(then: Then) -> Result<String, String> {
    const H264_PARAMS: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x1F, 0xAC, 0xD9, 0x40, 0x50, 0x05, 0xBB, 0x01,
        0x10, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00, 0x03, 0x03, 0xC0, 0xF1, 0x83, 0x19, 0x60,
        0x00, 0x00, 0x00, 0x01, 0x68, 0xEE, 0x3C, 0xB0,
    ];
    const H264_IDR: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x10, 0xFF, 0xFE, 0xF6, 0xF0, 0xA5, 0x5A,
        0x80,
    ];
    let mut rec = ActiveMp4Recording::start(
        RecordingTarget::Stream(1),
        "cranvr-recording",
        320,
        180,
        60,
        Codec::H264,
    )?;
    let now = cpu::now_nanos();
    rec.push_video(now, true, H264_PARAMS, H264_IDR);
    rec.push_video(now.saturating_add(16_666_667), false, H264_PARAMS, H264_IDR);
    let silence = [0u8; 4 * 480];
    rec.push_audio(&silence);
    let _ = rec.finish_and_store(then)?;
    Ok(String::from("cranvr-recording"))
}
