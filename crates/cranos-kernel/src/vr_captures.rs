//! Bare-metal CranVR persistence, capture storage, PNG cutouts/screenshots, zero-reencode MP4
//! recording, and non-ADB Quest capture receiver.
//!
//! - Host Ed25519 identity (`CRANVR.ID`) and paired headset keys (`CRANVR.KEY`) persist across
//!   reboots on the EFI System Partition via `fat32::save`.
//! - Screenshots, polygon cutouts, MP4 recordings, and synced Quest captures go into a bounded
//!   128 MiB RAM store served over `/vr/captures` and `/vr/captures/<name>`. A job of the desktop core
//!   gives each of them to a FAT volume with enough space while the desktop goes on. See [`poll`].

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::io::Cursor;
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureStore, CaptureTarget, MAX_SINGLE_CAPTURE_BYTES, PendingCapture,
    RECORDINGS_SUBDIR, SCREENSHOTS_SUBDIR, SavedCaptureNote, choose_capture_target,
    classify_capture_file, is_safe_capture_filename,
};
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    format_capture_limit_err, join_slash_into, write_vr_capture_filename_into,
};
use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    InlineKeyMap, parse_paired_keys_hex_into,
};
use cranos_runtime::live_surface_batch::write_hex_lower;
use cranos_runtime::vr_host_hotpath::{
    AnnexBCodec, ends_with_ascii_ignore_case, inspect_annex_b_bitstream, write_capture_answer_json,
    write_capture_list_json, write_capture_retry_all_json,
};
use cranos_runtime::work_state::{SaveToken, WorkState};
use cranvr_host_core::{
    CutoutOutput, Mp4Summary, Mp4VideoCodec, Mp4Writer, PackedImage, PixelFormat, cut_from_packed,
};
use cranvr_proto::identity::{Identity, KEY_LEN};
use cranvr_proto::message::{CaptureKind, CaptureOrigin, ClientCaptureEvent};
use cranvr_proto::wire::Codec;

use crate::net::HttpClient;
use crate::read_later::Look;
use crate::{cpu, fat32, fb, kprintln};

const IDENTITY_ESP_PATH: &str = "/esp/CRANVR.ID";
const PAIRED_ESP_PATH: &str = "/esp/CRANVR.KEY";

const MAX_INFLIGHT_TRANSFERS: usize = 4;
const MAX_COLLISION_RETRIES: u8 = 32;

// ============================================================================
// ESP Identity & Paired Headset Key Persistence
// ============================================================================

/// Loads CranOS's persistent CranVR Ed25519 identity from ESP FAT32, generating and saving a
/// fresh RDRAND-seeded key if none exists yet.
pub fn load_or_create_identity() -> Identity {
    if let Ok(raw) = fat32::read_file(IDENTITY_ESP_PATH, 128)
        && raw.len() == KEY_LEN
    {
        let mut seed = [0u8; KEY_LEN];
        seed.copy_from_slice(&raw);
        return Identity::from_seed(seed);
    }
    let identity = Identity::generate().unwrap_or_else(|_| {
        // Fallback entropy from monotonic TSC if RDRAND is unavailable.
        let mut seed = [0u8; KEY_LEN];
        let mut x = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
        for chunk in seed.as_chunks_mut::<8>().0 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            *chunk = z.to_le_bytes();
        }
        Identity::from_seed(seed)
    });
    match fat32::save(IDENTITY_ESP_PATH, &identity.seed()) {
        Ok(()) => kprintln!("[vr] saves the new host identity"),
        Err(err) => kprintln!("[vr] host identity ephemeral (ESP write skipped: {err})"),
    }
    identity
}

/// Loads all previously approved Quest 3 Ed25519 public keys from ESP FAT32.
pub fn load_paired_keys() -> Vec<[u8; KEY_LEN]> {
    let Ok(raw) = fat32::read_file(PAIRED_ESP_PATH, 16 * 1024) else {
        return Vec::new();
    };
    let Ok(text) = core::str::from_utf8(&raw) else {
        return Vec::new();
    };
    let mut keys = Vec::new();
    parse_paired_keys_hex_into(text, &mut keys);
    keys
}

/// Persists the list of approved headset Ed25519 public keys to ESP FAT32.
pub fn save_paired_keys(keys: &[[u8; KEY_LEN]]) {
    let mut text = String::with_capacity(keys.len().saturating_mul(KEY_LEN * 2 + 1));
    for key in keys {
        write_hex_lower(&mut text, key);
        text.push('\n');
    }
    match fat32::save(PAIRED_ESP_PATH, text.as_bytes()) {
        Ok(()) => kprintln!("[vr] saves {} paired key(s)", keys.len()),
        Err(err) => kprintln!("[vr] paired key persistence skipped ({err})"),
    }
}

// ============================================================================
// Persistent Capture Store (/data/Pictures/Screenshots, /data/Videos/Recordings)
// with Bounded RAM Staging/Cache (/vr/captures)
// ============================================================================

/// Outcome of storing a capture: distinguishes confirmed durable persistence from RAM-only fallback.
pub type SavedCapture = SavedCaptureNote;

static CAPTURE_STORE: Mutex<CaptureStore> = Mutex::new(CaptureStore::new());

fn store_lock() -> MutexGuard<'static, CaptureStore> {
    CAPTURE_STORE.lock().unwrap_or_else(|e| e.into_inner())
}

fn unique_name(prefix: &str, ext: &str, seq: u32) -> String {
    let at = crate::local_time::now();
    let ms = if at.as_ref().is_some_and(|dt| dt.year >= 2020) {
        0
    } else {
        cpu::now_nanos() / 1_000_000
    };
    let mut out = String::with_capacity(prefix.len() + ext.len() + 26);
    write_vr_capture_filename_into(&mut out, prefix, ext, seq, at, ms);
    out
}

// Adds the pictures and the recordings of the disks to the list. Only a remote request needs the list. The
// first one waits for the disks.
fn ensure_hydrated() {
    if store_lock().is_hydrated() {
        return;
    }
    let mut roots = fat32::data_mounts();
    roots.push(String::from("/esp/CRANOS"));

    let mut discovered = Vec::new();
    let mut dir = String::with_capacity(96);
    for root in &roots {
        for (subdir, is_video_dir) in [(SCREENSHOTS_SUBDIR, false), (RECORDINGS_SUBDIR, true)] {
            join_slash_into(&mut dir, root, subdir);
            let Ok(items) = fat32::list_dir(&dir) else {
                continue;
            };
            for (name, is_dir, size) in items {
                if is_dir || size == 0 {
                    continue;
                }
                let Some((kind, content_type)) = classify_capture_file(&name, is_video_dir) else {
                    continue;
                };
                let mut full_path = String::with_capacity(dir.len() + 1 + name.len());
                join_slash_into(&mut full_path, &dir, &name);
                discovered.push((name, kind, content_type, size as usize, full_path));
            }
        }
    }

    store_lock().hydrate_discovered(discovered);
}

static ROOT: Mutex<Option<String>> = Mutex::new(None);

/// A look at the disks has found the volume for captures. When writable storage transitions from
/// unavailable to ready, queues a single non-blocking retry pass for any retained RAM captures.
pub fn set_storage_root(root: Option<String>) {
    let became_ready = {
        let mut guard = lock(&ROOT);
        let was_none = guard.is_none();
        let is_some = root.is_some();
        *guard = root;
        was_none && is_some
    };
    if became_ready {
        retry_unsaved_with(Then::Toast("Saved"));
    }
}

/// Number of captures currently retained in RAM awaiting durable storage confirmation.
pub fn ram_only_count() -> usize {
    store_lock().ram_only_count()
}

/// The volume for captures after the last look at the disks. `None`: captures stay in the memory.
pub fn active_storage_root() -> Option<String> {
    lock(&ROOT).clone()
}

/// Chooses the volume for a small picture.
pub fn storage_root(sizes: &fat32::Sizes) -> Option<String> {
    choose_capture_target(&sizes.data, sizes.esp_free, "screenshot", "probe.png", 1024)
        .ok()
        .map(|t| t.root_dir)
}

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

impl Job {
    // Gives the file to the writer of the volume.
    fn write(&mut self, mut target: CaptureTarget) -> Result<Option<String>, &'static str> {
        join_slash_into(&mut target.full_path, &target.full_dir, &self.name);
        let number = fat32::save_new(
            &target.full_path,
            Arc::clone(&self.bytes),
            target.min_free_reserve,
        )?;
        self.step = Step::Write(number, target);
        Ok(None)
    }
}

static JOBS: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());
static HEADSET_NOTES: Mutex<VecDeque<(CaptureKind, String)>> = Mutex::new(VecDeque::new());
type AnswerAllEntry = ((usize, u64), (usize, usize));

// Per-client results of remote requests in [`Then::AnswerAll`]: `(persisted, failed)`.
static TRIED: Mutex<Vec<AnswerAllEntry>> = Mutex::new(Vec::new());

fn lock<T>(what: &'static Mutex<T>) -> MutexGuard<'static, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}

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

/// Aggregate [`WorkState`] across all captures currently tracked in the store.
///
/// Empty store resolves to [`WorkState::Unknown`]; any pending, RAM-only, or flush-failed
/// capture resolves to [`WorkState::Unsaved`].
pub fn work_state() -> WorkState {
    store_lock().work_state()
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
                            let Step::Write(_, target) =
                                core::mem::replace(&mut job.step, Step::New)
                            else {
                                unreachable!()
                            };
                            job.name = renamed;
                            job.collision_retries = job.collision_retries.saturating_add(1);
                            job.write(target).map_err(|why| (false, why))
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

/// Runs a complete consent-gated Quest `LibrarySync` transfer through
/// [`BareMetalClientCaptureReceiver`] (`FileStart` -> `FileChunk` -> `FileEnd`).
pub fn receive_quest_sync_capture(
    kind: CaptureKind,
    hint_name: &str,
    data: Vec<u8>,
    then: Then,
) -> Result<String, String> {
    let mut rx = BareMetalClientCaptureReceiver::default();
    let total_bytes = u64::try_from(data.len()).unwrap_or(u64::MAX);
    if let Some(ClientCaptureNotice::Error { message, .. }) = rx.on_event_with_then(
        ClientCaptureEvent::FileStart {
            transfer_id: 1,
            kind,
            origin: CaptureOrigin::LibrarySync,
            name: String::from(hint_name),
            total_bytes,
            started_at_client_ns: cpu::now_nanos(),
        },
        then,
    ) {
        return Err(message);
    }
    let chunk_size = (data.len() / 2).max(1);
    for chunk in data.chunks(chunk_size) {
        if let Some(ClientCaptureNotice::Error { message, .. }) = rx.on_event_with_then(
            ClientCaptureEvent::FileChunk {
                transfer_id: 1,
                data: chunk.to_vec(),
            },
            then,
        ) {
            return Err(message);
        }
    }
    match rx.on_event_with_then(ClientCaptureEvent::FileEnd { transfer_id: 1 }, then) {
        Some(ClientCaptureNotice::Received(_)) => Ok(String::from(hint_name)),
        Some(ClientCaptureNotice::Error { message, .. }) => Err(message),
        _ => Err(String::from("Headset capture transfer failed.")),
    }
}

/// Explicitly discards one unsaved RAM-only capture by sanitized filename.
pub fn discard_unsaved_capture(name: &str) -> Result<usize, &'static str> {
    let clean = name.trim().trim_start_matches('/');
    store_lock().discard_unsaved(clean)
}

fn retry_unsaved_with(then: Then) -> usize {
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

/// Returns a JSON listing of all stored captures (both durable and RAM-only) for `GET /vr/captures`.
pub fn list_captures_json() -> String {
    ensure_hydrated();
    let storage_root = active_storage_root();
    let st = store_lock();
    let est = 192 + st.entries().len().saturating_mul(256);
    let mut out = String::with_capacity(est);
    write_capture_list_json(&mut out, &st, storage_root.as_deref());
    out
}

/// Retrieves one stored capture by exact sanitized filename for `GET /vr/captures/<name>`.
pub fn read_capture(name: &str) -> Option<(&'static str, Arc<Vec<u8>>)> {
    let clean = name.trim().trim_start_matches('/');
    if !is_safe_capture_filename(clean) {
        return None;
    }
    ensure_hydrated();
    enum CaptureLookup {
        Cached(&'static str, Arc<Vec<u8>>),
        Disk(&'static str, String, usize),
    }
    let found = {
        let st = store_lock();
        let entry = st.find_by_name(clean)?;
        if let Some(bytes) = entry.bytes.as_ref() {
            CaptureLookup::Cached(entry.content_type, Arc::clone(bytes))
        } else {
            CaptureLookup::Disk(
                entry.content_type,
                entry.persisted_path.clone()?,
                entry.size_bytes,
            )
        }
    };
    match found {
        CaptureLookup::Cached(content_type, bytes) => Some((content_type, bytes)),
        CaptureLookup::Disk(content_type, path, size_bytes) => {
            let limit = size_bytes.clamp(1, MAX_SINGLE_CAPTURE_BYTES);
            fat32::read_complete(&path, limit)
                .ok()
                .map(|bytes| (content_type, Arc::new(bytes)))
        }
    }
}

pub fn capture_count() -> usize {
    ensure_hydrated();
    store_lock().entries().len()
}

// ============================================================================
// Lossless PNG Screenshots & Freehand Polygon Cutouts
// ============================================================================

pub const fn to_core_pixel_format(fmt: DesktopPixelFormat) -> PixelFormat {
    match fmt {
        DesktopPixelFormat::Bgrx8 => PixelFormat::Bgrx8,
        DesktopPixelFormat::Rgbx8 => PixelFormat::Rgbx8,
    }
}

/// Cuts an arbitrary closed polygon (`polygon_uv`) from a packed desktop snapshot into a
/// transparent lossless RGBA8 PNG.
pub fn cut_desktop_polygon(
    width: u32,
    height: u32,
    stride: usize,
    fmt: DesktopPixelFormat,
    pixels: &[u8],
    polygon_uv: &[[f32; 2]],
) -> Result<CutoutOutput, String> {
    cut_from_packed(
        PackedImage {
            width,
            height,
            stride,
            format: to_core_pixel_format(fmt),
            pixels,
        },
        polygon_uv,
    )
}

/// Encodes a full-frame opaque lossless PNG screenshot from a packed desktop snapshot.
pub fn encode_desktop_screenshot_png(
    width: u32,
    height: u32,
    stride: usize,
    fmt: DesktopPixelFormat,
    pixels: &[u8],
) -> Result<Vec<u8>, String> {
    const FULL_RECT: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    cut_desktop_polygon(width, height, stride, fmt, pixels, &FULL_RECT).map(|out| out.png)
}

// ============================================================================
// Annex-B Parameter-Set & Keyframe Scanner (Zero Steady-State Allocation)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct ParameterSets {
    bytes: Vec<u8>,
}

impl ParameterSets {
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnexBInfo {
    pub keyframe: bool,
    pub params_changed: bool,
}

/// Extracts Annex-B parameter sets (VPS/SPS/PPS for HEVC; SPS/PPS for H.264) and detects IDR/CRA
/// keyframes without allocating on steady P-frames.
pub fn inspect_annex_b(
    codec: Codec,
    bitstream: &[u8],
    params: &mut ParameterSets,
    scratch: &mut Vec<u8>,
) -> AnnexBInfo {
    let mapped = match codec {
        Codec::Hevc => AnnexBCodec::Hevc,
        Codec::H264 => AnnexBCodec::H264,
        _ => {
            scratch.clear();
            return AnnexBInfo {
                keyframe: false,
                params_changed: false,
            };
        }
    };
    let scan = inspect_annex_b_bitstream(mapped, bitstream, &mut params.bytes, scratch);
    AnnexBInfo {
        keyframe: scan.keyframe,
        params_changed: scan.params_changed,
    }
}

// ============================================================================
// Zero-Reencode In-Memory MP4 Recorder
// ============================================================================

/// Target video source tapped by an active zero-reencode MP4 recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingTarget {
    /// Taps an existing encoded stream (`0` = VR eye stream, `1` = CranOS desktop stream).
    Stream(u8),
    /// Drives dedicated Host NVENC channel 3 encoding a cropped display rectangle `[x, y, w, h]`.
    CropChannel { stream: u8, crop_px: [u32; 4] },
}

/// Active zero-reencode HEVC/H.264 + 48 kHz stereo PCM MP4 recorder backed by `Cursor<Vec<u8>>`.
pub struct ActiveMp4Recording {
    pub target: RecordingTarget,
    prefix: &'static str,
    writer: Mp4Writer<Cursor<Vec<u8>>>,
    started_ns: Option<u64>,
    got_keyframe: bool,
    approx_bytes: usize,
    full: bool,
}

impl ActiveMp4Recording {
    pub fn start(
        target: RecordingTarget,
        prefix: &'static str,
        width: u32,
        height: u32,
        fps: u32,
        codec: Codec,
    ) -> Result<Self, String> {
        let mp4_codec = match codec {
            Codec::Hevc => Mp4VideoCodec::Hevc,
            Codec::H264 => Mp4VideoCodec::H264,
            _ => return Err(String::from("MP4 recording requires HEVC or H.264.")),
        };
        let buf = Vec::with_capacity(2 * 1024 * 1024);
        let writer = Mp4Writer::new(Cursor::new(buf), width, height, fps.max(1), mp4_codec)?;
        Ok(Self {
            target,
            prefix,
            writer,
            started_ns: None,
            got_keyframe: false,
            approx_bytes: 0,
            full: false,
        })
    }

    pub fn is_full(&self) -> bool {
        self.full
    }

    pub fn elapsed_secs(&self, now_ns: u64) -> u64 {
        self.started_ns
            .map_or(0, |s| now_ns.saturating_sub(s) / 1_000_000_000)
    }

    pub fn push_video(
        &mut self,
        now_ns: u64,
        is_keyframe: bool,
        param_sets: &[u8],
        annex_b: &[u8],
    ) {
        if self.full {
            return;
        }
        if !self.got_keyframe {
            if !is_keyframe {
                return;
            }
            self.got_keyframe = true;
            self.started_ns = Some(now_ns);
            if !param_sets.is_empty() {
                let _ = self.writer.push_video_annex_b(0, param_sets);
            }
        }
        if self.approx_bytes.saturating_add(annex_b.len()) + 512 * 1024 > MAX_SINGLE_CAPTURE_BYTES {
            self.full = true;
            return;
        }
        let pts_ns = now_ns.saturating_sub(self.started_ns.unwrap_or(now_ns));
        if self.writer.push_video_annex_b(pts_ns, annex_b).is_ok() {
            self.approx_bytes = self.approx_bytes.saturating_add(annex_b.len());
        }
    }

    pub fn push_audio(&mut self, pcm_s16le_48k_stereo: &[u8]) {
        if self.full || !self.got_keyframe {
            return;
        }
        if self.approx_bytes.saturating_add(pcm_s16le_48k_stereo.len()) + 512 * 1024
            > MAX_SINGLE_CAPTURE_BYTES
        {
            self.full = true;
            return;
        }
        if self.writer.push_audio_s16le(pcm_s16le_48k_stereo).is_ok() {
            self.approx_bytes = self.approx_bytes.saturating_add(pcm_s16le_48k_stereo.len());
        }
    }

    /// Finalizes `moov` and gives the MP4 to the disk in the background. See [`save_capture`].
    pub fn finish_and_store(self, then: Then) -> Result<Mp4Summary, String> {
        let prefix = self.prefix;
        let (summary, cursor) = self.writer.finish()?;
        let bytes = cursor.into_inner();
        save_capture(prefix, "mp4", "video/mp4", "video", bytes, then)?;
        Ok(summary)
    }
}

// ============================================================================
// Non-ADB Quest Capture & Native Media Sync Receiver (RAM-Backed)
// ============================================================================

/// Outcome produced by [`BareMetalClientCaptureReceiver::on_event`].
#[derive(Clone, Debug)]
pub enum ClientCaptureNotice {
    State {
        recording: bool,
        capturing: bool,
        finalizing: bool,
    },
    SyncStatus {
        enabled: bool,
        permitted: bool,
        blocked: bool,
    },
    Error {
        kind: CaptureKind,
        message: String,
    },
    // The file is here and goes to the disk. [`take_headset_note`] has the result.
    Received(CaptureKind),
}

struct InFlightTransfer {
    kind: CaptureKind,
    origin: CaptureOrigin,
    prefix: &'static str,
    ext: &'static str,
    content_type: &'static str,
    expected_bytes: usize,
    data: Vec<u8>,
}

/// Receives consent-gated Quest ScreenShare and MediaStore LibrarySync files over TCP into the
/// bounded RAM `CaptureStore`.
#[derive(Default)]
pub struct BareMetalClientCaptureReceiver {
    transfers: InlineKeyMap<u32, InFlightTransfer, MAX_INFLIGHT_TRANSFERS>,
}

impl BareMetalClientCaptureReceiver {
    pub fn clear(&mut self) {
        self.transfers.clear();
    }

    pub fn on_event(&mut self, event: ClientCaptureEvent) -> Option<ClientCaptureNotice> {
        self.on_event_with_then(event, Then::Nothing)
    }

    fn on_event_with_then(
        &mut self,
        event: ClientCaptureEvent,
        override_then: Then,
    ) -> Option<ClientCaptureNotice> {
        match event {
            ClientCaptureEvent::State {
                recording,
                capturing,
                finalizing,
            } => Some(ClientCaptureNotice::State {
                recording,
                capturing,
                finalizing,
            }),
            ClientCaptureEvent::SyncStatus {
                enabled,
                permitted,
                blocked,
            } => Some(ClientCaptureNotice::SyncStatus {
                enabled,
                permitted,
                blocked,
            }),
            ClientCaptureEvent::Error { kind, message, .. } => {
                Some(ClientCaptureNotice::Error { kind, message })
            }
            ClientCaptureEvent::FileStart {
                transfer_id,
                kind,
                origin,
                name,
                total_bytes,
                ..
            } => {
                if self.transfers.len() >= MAX_INFLIGHT_TRANSFERS {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Too many concurrent headset capture transfers."),
                    });
                }
                let expected = usize::try_from(total_bytes).unwrap_or(usize::MAX);
                if expected == 0 || expected > MAX_SINGLE_CAPTURE_BYTES {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: format_capture_limit_err(MAX_SINGLE_CAPTURE_BYTES / (1024 * 1024)),
                    });
                }
                let (ext, content_type) = choose_ext_and_mime(kind, &name);
                let prefix = match origin {
                    CaptureOrigin::ScreenShare => "cranvr-headset",
                    CaptureOrigin::LibrarySync => "quest-sync",
                };
                if self
                    .transfers
                    .insert(
                        transfer_id,
                        InFlightTransfer {
                            kind,
                            origin,
                            prefix,
                            ext,
                            content_type,
                            expected_bytes: expected,
                            data: Vec::with_capacity(expected.min(4 * 1024 * 1024)),
                        },
                    )
                    .is_err()
                {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Too many concurrent headset capture transfers."),
                    });
                }
                None
            }
            ClientCaptureEvent::FileChunk { transfer_id, data } => {
                let tx = self.transfers.get_mut(&transfer_id)?;
                if tx.data.len().saturating_add(data.len()) > tx.expected_bytes {
                    let kind = tx.kind;
                    self.transfers.remove(&transfer_id);
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Headset capture transfer exceeded declared size."),
                    });
                }
                tx.data.extend_from_slice(&data);
                None
            }
            ClientCaptureEvent::FileEnd { transfer_id } => {
                let tx = self.transfers.remove(&transfer_id)?;
                if tx.data.len() != tx.expected_bytes {
                    return Some(ClientCaptureNotice::Error {
                        kind: tx.kind,
                        message: String::from("Headset capture transfer ended incomplete."),
                    });
                }
                let kind_str = match tx.kind {
                    CaptureKind::Screenshot => "screenshot",
                    CaptureKind::Video => "video",
                };
                let verb = match tx.origin {
                    CaptureOrigin::ScreenShare => "Saved",
                    CaptureOrigin::LibrarySync => "Synced",
                };
                let then = match override_then {
                    Then::Nothing => Then::Headset(tx.kind, verb),
                    custom => custom,
                };
                match save_capture(tx.prefix, tx.ext, tx.content_type, kind_str, tx.data, then) {
                    Ok(_) => Some(ClientCaptureNotice::Received(tx.kind)),
                    Err(message) => Some(ClientCaptureNotice::Error {
                        kind: tx.kind,
                        message,
                    }),
                }
            }
        }
    }
}

fn choose_ext_and_mime(kind: CaptureKind, hint: &str) -> (&'static str, &'static str) {
    match kind {
        CaptureKind::Screenshot => {
            if ends_with_ascii_ignore_case(hint, ".jpg")
                || ends_with_ascii_ignore_case(hint, ".jpeg")
            {
                ("jpg", "image/jpeg")
            } else {
                ("png", "image/png")
            }
        }
        CaptureKind::Video => ("mp4", "video/mp4"),
    }
}
