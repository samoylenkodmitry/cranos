//! Bare-metal CranVR persistence, capture storage, PNG cutouts/screenshots, zero-reencode MP4
//! recording, and non-ADB Quest capture receiver.
//!
//! - Host Ed25519 identity (`CRANVR.ID`) and paired headset keys (`CRANVR.KEY`) persist across
//!   reboots on the EFI System Partition via `fat32::save`.
//! - Screenshots, polygon cutouts, MP4 recordings, and synced Quest captures go into a bounded
//!   128 MiB RAM store served over `/vr/captures` and `/vr/captures/<name>`. A job of the desktop core
//!   gives each of them to a FAT volume with enough space while the desktop goes on. See [`poll`].

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::io::Cursor;
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::capture_storage::{
    CaptureTarget, RECORDINGS_SUBDIR, SCREENSHOTS_SUBDIR, choose_capture_target, classify_capture_file,
    is_safe_capture_filename,
};
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranos_runtime::work_state::{
    DocumentWork, EvictionPlan, SaveOutcome, SaveToken, WorkState, plan_ram_eviction,
};
use cranvr_host_core::{
    CutoutOutput, Mp4Summary, Mp4VideoCodec, Mp4Writer, PackedImage, PixelFormat, cut_from_packed,
};
use cranvr_proto::identity::{Identity, KEY_LEN, from_hex, to_hex};
use cranvr_proto::message::{CaptureKind, CaptureOrigin, ClientCaptureEvent};
use cranvr_proto::wire::Codec;

use crate::net::HttpClient;
use crate::read_later::Look;
use crate::{cpu, fat32, fb, kprintln};

const IDENTITY_ESP_PATH: &str = "/esp/CRANVR.ID";
const PAIRED_ESP_PATH: &str = "/esp/CRANVR.KEY";

const MAX_STORE_BYTES: usize = 128 * 1024 * 1024;
const MAX_SINGLE_CAPTURE_BYTES: usize = 96 * 1024 * 1024;
const MAX_INFLIGHT_TRANSFERS: usize = 4;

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
        for chunk in seed.chunks_exact_mut(8) {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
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
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(key) = from_hex(trimmed)
            && !keys.contains(&key)
        {
            keys.push(key);
        }
    }
    keys
}

/// Persists the list of approved headset Ed25519 public keys to ESP FAT32.
pub fn save_paired_keys(keys: &[[u8; KEY_LEN]]) {
    let mut text = String::new();
    for key in keys {
        text.push_str(&to_hex(key));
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
#[derive(Clone, Debug)]
pub struct SavedCapture {
    pub name: String,
    pub bytes: usize,
    pub persisted_path: Option<String>,
    pub persist_error: Option<String>,
}

impl SavedCapture {
    pub fn user_note(&self, verb: &str) -> String {
        if let Some(ref path) = self.persisted_path {
            format!("{verb}: {path}")
        } else if let Some(ref err) = self.persist_error {
            format!("RAM only ({err}): {}", self.name)
        } else {
            format!("RAM only: {}", self.name)
        }
    }
}

struct StoredCapture {
    name: String,
    content_type: &'static str,
    kind: &'static str,
    size_bytes: usize,
    bytes: Option<Arc<Vec<u8>>>,
    persisted_path: Option<String>,
    persist_error: Option<String>,
    created_ns: u64,
    work: DocumentWork,
}

struct CaptureStoreState {
    entries: VecDeque<StoredCapture>,
    ram_bytes: usize,
    seq: u32,
    next_work_id: u64,
    hydrated: bool,
}

impl CaptureStoreState {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            ram_bytes: 0,
            seq: 0,
            next_work_id: 1,
            hydrated: false,
        }
    }

    fn alloc_work_id(&mut self) -> u64 {
        let id = self.next_work_id;
        self.next_work_id = self.next_work_id.saturating_add(1).max(1);
        id
    }

    fn new_name(&mut self, prefix: &str, ext: &str) -> String {
        loop {
            self.seq = self.seq.wrapping_add(1);
            let name = unique_name(prefix, ext, self.seq);
            if !self.entries.iter().any(|e| e.name.eq_ignore_ascii_case(&name)) {
                return name;
            }
        }
    }

    /// Gives a capture another name.
    fn rename(&mut self, old: &str) -> String {
        let (stem, ext) = old.rsplit_once('.').unwrap_or((old, "png"));
        self.seq = self.seq.wrapping_add(1);
        let name = format!("{stem}-{:03}.{ext}", self.seq);
        if let Some(entry) = self.entries.iter_mut().find(|e| e.name == old) {
            entry.name = name.clone();
        }
        name
    }
}

static CAPTURE_STORE: Mutex<CaptureStoreState> = Mutex::new(CaptureStoreState::new());

fn store_lock() -> MutexGuard<'static, CaptureStoreState> {
    CAPTURE_STORE.lock().unwrap_or_else(|e| e.into_inner())
}

fn unique_name(prefix: &str, ext: &str, seq: u32) -> String {
    if let Some(at) = crate::local_time::now().filter(|at| at.year >= 2020) {
        format!(
            "{prefix}-{:04}-{:02}-{:02}-{:02}{:02}{:02}-{seq:03}.{ext}",
            at.year, at.month, at.day, at.hour, at.minute, at.second
        )
    } else {
        let ms = cpu::now_nanos() / 1_000_000;
        format!("{prefix}-t{ms:09}-{seq:03}.{ext}")
    }
}

/// Adds the pictures and the recordings of the disks to the list. Only a remote request needs the list. The
/// first one waits for the disks.
fn ensure_hydrated() {
    if store_lock().hydrated {
        return;
    }
    let mut roots = fat32::data_mounts();
    roots.push(String::from("/esp/CRANOS"));

    let mut discovered = Vec::new();
    for root in roots {
        for (subdir, is_video_dir) in [(SCREENSHOTS_SUBDIR, false), (RECORDINGS_SUBDIR, true)] {
            let dir = format!("{root}/{subdir}");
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
                discovered.push(StoredCapture {
                    persisted_path: Some(format!("{dir}/{name}")),
                    name,
                    content_type,
                    kind,
                    size_bytes: size as usize,
                    bytes: None,
                    persist_error: None,
                    created_ns: 0,
                    work: DocumentWork::new_clean(0),
                });
            }
        }
    }

    let mut st = store_lock();
    st.hydrated = true;
    for mut item in discovered {
        if !st.entries.iter().any(|e| e.name.eq_ignore_ascii_case(&item.name)) {
            let id = st.alloc_work_id();
            item.work = DocumentWork::new_clean(id);
            st.entries.push_back(item);
        }
    }
}

static ROOT: Mutex<Option<String>> = Mutex::new(None);

/// A look at the disks has found the volume for captures.
pub fn set_storage_root(root: Option<String>) {
    *lock(&ROOT) = root;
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
    /// The answer to a remote request that asked for this picture.
    Answer(HttpClient),
    /// The answer to a remote request that tries all captures in the memory again.
    AnswerAll(HttpClient),
    Nothing,
}

enum Step {
    New,
    /// The search for the volume.
    Search(Look<Result<CaptureTarget, &'static str>>),
    /// The writer of the volume has the file. The number belongs to [`fat32::result`].
    Write(u64, CaptureTarget),
}

/// A capture on its way to the disk.
struct Job {
    name: String,
    kind: &'static str,
    bytes: Arc<Vec<u8>>,
    save_token: SaveToken,
    then: Then,
    step: Step,
}

impl Job {
    /// Gives the file to the writer of the volume.
    fn write(&mut self, mut target: CaptureTarget) -> Result<Option<String>, &'static str> {
        target.full_path = format!("{}/{}", target.full_dir, self.name);
        let number = fat32::save_new(&target.full_path, Arc::clone(&self.bytes), target.min_free_reserve)?;
        self.step = Step::Write(number, target);
        Ok(None)
    }
}

static JOBS: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());
static HEADSET_NOTES: Mutex<VecDeque<(CaptureKind, String)>> = Mutex::new(VecDeque::new());
/// The results of the remote request in [`Then::AnswerAll`]: on the disk, refused.
static TRIED: Mutex<(usize, usize)> = Mutex::new((0, 0));

fn lock<T>(what: &'static Mutex<T>) -> MutexGuard<'static, T> {
    what.lock().unwrap_or_else(|e| e.into_inner())
}

fn add_job(name: String, kind: &'static str, bytes: Arc<Vec<u8>>, save_token: SaveToken, then: Then) {
    lock(&JOBS).push_back(Job { name, kind, bytes, save_token, then, step: Step::New });
}

/// Aggregate [`WorkState`] across all captures currently tracked in the store.
///
/// Empty store resolves to [`WorkState::Unknown`]; any pending, RAM-only, or flush-failed
/// capture resolves to [`WorkState::Unsaved`].
pub fn work_state() -> WorkState {
    WorkState::combine(store_lock().entries.iter().map(|e| e.work.state()))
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
    if bytes.is_empty() {
        return Err(String::from("Capture produced no bytes."));
    }
    if bytes.len() > MAX_SINGLE_CAPTURE_BYTES {
        return Err(format!(
            "Capture exceeds {} MiB limit.",
            MAX_SINGLE_CAPTURE_BYTES / (1024 * 1024)
        ));
    }
    let bytes = Arc::new(bytes);
    let size_bytes = bytes.len();
    let mut st = store_lock();
    let name = st.new_name(prefix, ext);
    // Drop cached RAM bytes only from durably Saved captures; never evict unsaved captures.
    let summary: Vec<(WorkState, usize)> = st
        .entries
        .iter()
        .map(|e| (e.work.state(), e.bytes.as_ref().map_or(0, |b| b.len())))
        .collect();
    match plan_ram_eviction(&summary, size_bytes, MAX_STORE_BYTES) {
        EvictionPlan::DropSavedCaches(indices) => {
            for idx in indices {
                if let Some(entry) = st.entries.get_mut(idx)
                    && let Some(buf) = entry.bytes.take()
                {
                    st.ram_bytes = st.ram_bytes.saturating_sub(buf.len());
                }
            }
        }
        EvictionPlan::PreserveUnsaved => {
            return Err(String::from(
                "Capture memory is full with unsaved captures. Free disk space and save them first.",
            ));
        }
    }
    let work_id = st.alloc_work_id();
    let mut work = DocumentWork::new_unsaved(work_id);
    let save_token = work.begin_save();
    st.ram_bytes = st.ram_bytes.saturating_add(size_bytes);
    st.entries.push_back(StoredCapture {
        name: name.clone(),
        content_type,
        kind,
        size_bytes,
        bytes: Some(Arc::clone(&bytes)),
        persisted_path: None,
        persist_error: None,
        created_ns: cpu::now_nanos(),
        work,
    });
    drop(st);
    add_job(name.clone(), kind, bytes, save_token, then);
    Ok(name)
}

async fn find_target(name: String, kind: &'static str, size: usize) -> Result<CaptureTarget, &'static str> {
    let sizes = fat32::sizes_later().await;
    set_storage_root(storage_root(&sizes));
    choose_capture_target(&sizes.data, sizes.esp_free, kind, &name, size as u64)
}

/// Works on the first capture on its way to the disk. Returns `true` while there is one.
pub fn poll() -> bool {
    let mut jobs = lock(&JOBS);
    let Some(job) = jobs.front_mut() else { return false };
    let result = match &mut job.step {
        Step::New => {
            let mut look = Look::new();
            look.start(find_target(job.name.clone(), job.kind, job.bytes.len()));
            job.step = Step::Search(look);
            return true;
        }
        Step::Search(look) => match look.poll() {
            None => return true,
            Some(Ok(target)) => job.write(target).map_err(|why| (SaveOutcome::Failed, why)),
            Some(Err(why)) => Err((SaveOutcome::Volatile, why)),
        },
        Step::Write(number, target) => match fat32::result(*number) {
            None => return true,
            Some(Ok(())) => Ok(Some(target.full_path.clone())),
            // A clock that went back can give the name of an older picture.
            Some(Err(fat32::EXISTS)) => {
                let target = target.clone();
                job.name = store_lock().rename(&job.name);
                job.write(target).map_err(|why| (SaveOutcome::Failed, why))
            }
            Some(Err(why)) => Err((SaveOutcome::Failed, why)),
        },
    };
    let (outcome, path) = match result {
        Ok(None) => return true,
        Ok(Some(path)) => (SaveOutcome::Durable, Ok(path)),
        Err((outcome, why)) => (outcome, Err(String::from(why))),
    };
    let Some(Job { name, kind, bytes, save_token, then, .. }) = jobs.pop_front() else { return false };
    let last_try = !jobs.iter().any(|job| matches!(job.then, Then::AnswerAll(_)));
    drop(jobs);
    let (persisted_path, persist_error) = match path {
        Ok(path) => {
            kprintln!("[vr] persisted capture: {path} ({} B)", bytes.len());
            (Some(path), None)
        }
        Err(why) => {
            kprintln!("[vr] capture kept in RAM only ({why}): {name} ({} B)", bytes.len());
            (None, Some(why))
        }
    };
    {
        let mut st = store_lock();
        if let Some(entry) = st.entries.iter_mut().find(|e| e.name == name) {
            entry.persisted_path = persisted_path.clone();
            entry.persist_error = persist_error.clone();
            let _ = entry.work.finish_save(save_token, outcome);
        } else if persisted_path.is_some() {
            let content_type = classify_capture_file(&name, kind == "video").map_or("application/octet-stream", |(_, ty)| ty);
            let work_id = st.alloc_work_id();
            st.entries.push_back(StoredCapture {
                name: name.clone(),
                content_type,
                kind,
                size_bytes: bytes.len(),
                bytes: None,
                persisted_path: persisted_path.clone(),
                persist_error: None,
                created_ns: cpu::now_nanos(),
                work: DocumentWork::new_clean(work_id),
            });
        }
    }
    tell(SavedCapture { name, bytes: bytes.len(), persisted_path, persist_error }, then, last_try);
    true
}

fn tell(saved: SavedCapture, then: Then, last_try: bool) {
    match then {
        Then::Toast(verb) => crate::cranpose_services_host::show_toast(saved.user_note(verb)),
        Then::Headset(kind, verb) => lock(&HEADSET_NOTES).push_back((kind, saved.user_note(verb))),
        Then::Answer(client) => {
            let body = serde_json::json!({
                "ok": true,
                "name": saved.name,
                "bytes": saved.bytes,
                "persisted": saved.persisted_path.is_some(),
                "path": saved.persisted_path,
                "persist_error": saved.persist_error,
                "note": saved.user_note("Saved"),
                "url": format!("/vr/captures/{}", saved.name),
            });
            answer(client, body);
        }
        Then::AnswerAll(client) => {
            let mut tried = lock(&TRIED);
            if saved.persisted_path.is_some() { tried.0 += 1 } else { tried.1 += 1 }
            if last_try {
                answer_all(client, core::mem::take(&mut tried));
            }
        }
        Then::Nothing => {}
    }
}

fn answer(client: HttpClient, body: serde_json::Value) {
    client.answer(&format!("{body}\n"));
}

fn answer_all(client: HttpClient, (persisted, failed): (usize, usize)) {
    let body = serde_json::json!({
        "ok": failed == 0,
        "persisted": persisted,
        "failed": failed,
        "storage_root": active_storage_root(),
    });
    answer(client, body);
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
    let (w, h, stride, fmt, pixels) =
        fb::snapshot_shadow_bytes().ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let png = encode_desktop_screenshot_png(w, h, stride, fmt, &pixels)?;
    save_capture(prefix, "png", "image/png", "screenshot", png, then)
}

/// Tries all captures again that are only in the memory. The answer comes after the last one.
pub fn retry_unsaved(client: HttpClient) {
    let unsaved: Vec<_> = {
        let jobs = lock(&JOBS);
        let mut st = store_lock();
        st.entries
            .iter_mut()
            .filter(|e| e.persisted_path.is_none() && !jobs.iter().any(|job| job.name == e.name))
            .filter_map(|e| {
                let bytes = Arc::clone(e.bytes.as_ref()?);
                let token = e.work.begin_save();
                Some((e.name.clone(), e.kind, bytes, token))
            })
            .collect()
    };
    if unsaved.is_empty() {
        return answer_all(client, (0, 0));
    }
    for (name, kind, bytes, token) in unsaved {
        add_job(name, kind, bytes, token, Then::AnswerAll(client));
    }
}

/// Returns a JSON listing of all stored captures (both durable and RAM-only) for `GET /vr/captures`.
pub fn list_captures_json() -> String {
    ensure_hydrated();
    let storage_root = active_storage_root();
    let st = store_lock();
    let mut ram_only_count = 0usize;
    let store_work = WorkState::combine(st.entries.iter().map(|e| e.work.state()));
    let items: Vec<serde_json::Value> = st
        .entries
        .iter()
        .map(|e| {
            if e.persisted_path.is_none() {
                ram_only_count += 1;
            }
            serde_json::json!({
                "name": e.name,
                "kind": e.kind,
                "content_type": e.content_type,
                "bytes": e.size_bytes,
                "persisted": e.persisted_path.is_some(),
                "work_state": e.work.state().as_str(),
                "path": e.persisted_path,
                "persist_error": e.persist_error,
                "created_ns": e.created_ns,
                "url": format!("/vr/captures/{}", e.name),
            })
        })
        .collect();
    serde_json::json!({
        "count": items.len(),
        "ram_only_count": ram_only_count,
        "work_state": store_work.as_str(),
        "storage_root": storage_root,
        "total_bytes": st.ram_bytes,
        "limit_bytes": MAX_STORE_BYTES,
        "captures": items,
    })
    .to_string()
}

/// Retrieves one stored capture by exact sanitized filename for `GET /vr/captures/<name>`.
pub fn read_capture(name: &str) -> Option<(&'static str, Arc<Vec<u8>>)> {
    let clean = name.trim().trim_start_matches('/');
    if !is_safe_capture_filename(clean) {
        return None;
    }
    ensure_hydrated();
    let (content_type, cached, persisted_path, size_bytes) = {
        let st = store_lock();
        let entry = st.entries.iter().rev().find(|e| e.name == clean)?;
        (
            entry.content_type,
            entry.bytes.clone(),
            entry.persisted_path.clone(),
            entry.size_bytes,
        )
    };
    if let Some(bytes) = cached {
        return Some((content_type, bytes));
    }
    let path = persisted_path?;
    let limit = size_bytes.max(1).min(MAX_SINGLE_CAPTURE_BYTES);
    fat32::read_complete(&path, limit)
        .ok()
        .map(|bytes| (content_type, Arc::new(bytes)))
}

pub fn capture_count() -> usize {
    ensure_hydrated();
    store_lock().entries.len()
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
    scratch.clear();
    let mut keyframe = false;
    let mut pos = 0usize;
    while let Some((start, sc_len)) = find_start_code(bitstream, pos) {
        let body_start = start + sc_len;
        let next = find_start_code(bitstream, body_start).map_or(bitstream.len(), |(s, _)| s);
        if body_start < next {
            let first = bitstream[body_start];
            match codec {
                Codec::Hevc => {
                    let nt = (first >> 1) & 0x3F;
                    if matches!(nt, 32..=34) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if matches!(nt, 19..=21) {
                        keyframe = true;
                    }
                }
                Codec::H264 => {
                    let nt = first & 0x1F;
                    if matches!(nt, 7 | 8) {
                        scratch.extend_from_slice(&[0, 0, 0, 1]);
                        scratch.extend_from_slice(&bitstream[body_start..next]);
                    } else if nt == 5 {
                        keyframe = true;
                    }
                }
                _ => {}
            }
        }
        pos = next;
    }

    let params_changed = if !scratch.is_empty() && scratch.as_slice() != params.bytes.as_slice() {
        params.bytes.clear();
        params.bytes.extend_from_slice(scratch);
        true
    } else {
        false
    };
    AnnexBInfo {
        keyframe,
        params_changed,
    }
}

fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, 4));
            }
        }
        i += 1;
    }
    None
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
    CropChannel {
        stream: u8,
        crop_px: [u32; 4],
    },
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
        if self
            .approx_bytes
            .saturating_add(pcm_s16le_48k_stereo.len())
            + 512 * 1024
            > MAX_SINGLE_CAPTURE_BYTES
        {
            self.full = true;
            return;
        }
        if self.writer.push_audio_s16le(pcm_s16le_48k_stereo).is_ok() {
            self.approx_bytes = self
                .approx_bytes
                .saturating_add(pcm_s16le_48k_stereo.len());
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
    /// The file is here and goes to the disk. [`take_headset_note`] has the result.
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
    transfers: BTreeMap<u32, InFlightTransfer>,
}

impl BareMetalClientCaptureReceiver {
    pub fn clear(&mut self) {
        self.transfers.clear();
    }

    pub fn on_event(&mut self, event: ClientCaptureEvent) -> Option<ClientCaptureNotice> {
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
                        message: format!(
                            "Headset capture exceeds {} MiB limit.",
                            MAX_SINGLE_CAPTURE_BYTES / (1024 * 1024)
                        ),
                    });
                }
                let (ext, content_type) = choose_ext_and_mime(kind, &name);
                let prefix = match (origin, kind) {
                    (CaptureOrigin::ScreenShare, CaptureKind::Screenshot) => "cranvr-headset",
                    (CaptureOrigin::ScreenShare, CaptureKind::Video) => "cranvr-headset",
                    (CaptureOrigin::LibrarySync, CaptureKind::Screenshot) => "quest-sync",
                    (CaptureOrigin::LibrarySync, CaptureKind::Video) => "quest-sync",
                };
                self.transfers.insert(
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
                );
                None
            }
            ClientCaptureEvent::FileChunk { transfer_id, data } => {
                let Some(tx) = self.transfers.get_mut(&transfer_id) else {
                    return None;
                };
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
                let then = Then::Headset(tx.kind, verb);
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
    let lower = hint.to_ascii_lowercase();
    match kind {
        CaptureKind::Screenshot => {
            if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
                ("jpg", "image/jpeg")
            } else {
                ("png", "image/png")
            }
        }
        CaptureKind::Video => ("mp4", "video/mp4"),
    }
}
