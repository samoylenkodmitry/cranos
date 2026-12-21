//! Bare-metal CranVR persistence, capture storage, PNG cutouts/screenshots, zero-reencode MP4
//! recording, and non-ADB Quest capture receiver.
//!
//! - Host Ed25519 identity (`CRANVR.ID`) and paired headset keys (`CRANVR.KEY`) persist across
//!   reboots on the EFI System Partition via `fat32::write_file_safe`.
//! - Screenshots, polygon cutouts, MP4 recordings, and synced Quest captures stay in a bounded
//!   128 MiB RAM store served over `/vr/captures` and `/vr/captures/<name>` without touching or
//!   risking exhaustion of the boot ESP filesystem.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use std::io::Cursor;
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::capture_storage::{
    RECORDINGS_SUBDIR, SCREENSHOTS_SUBDIR, choose_capture_target, classify_capture_file,
    is_safe_capture_filename,
};
use cranos_runtime::host_desktop::DesktopPixelFormat;
use cranvr_host_core::{
    CutoutOutput, Mp4Summary, Mp4VideoCodec, Mp4Writer, PackedImage, PixelFormat, cut_from_packed,
};
use cranvr_proto::identity::{Identity, KEY_LEN, from_hex, to_hex};
use cranvr_proto::message::{CaptureKind, CaptureOrigin, ClientCaptureEvent};
use cranvr_proto::wire::Codec;

use crate::{cpu, fat32, fb, kprintln, power};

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
    match fat32::write_file_safe(IDENTITY_ESP_PATH, &identity.seed()) {
        Ok(msg) => kprintln!("[vr] persisted host identity: {msg}"),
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
    match fat32::write_file_safe(PAIRED_ESP_PATH, text.as_bytes()) {
        Ok(msg) => kprintln!("[vr] saved {} paired key(s): {msg}", keys.len()),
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
    bytes: Option<Vec<u8>>,
    persisted_path: Option<String>,
    persist_error: Option<String>,
    created_ns: u64,
}

struct CaptureStoreState {
    entries: VecDeque<StoredCapture>,
    ram_bytes: usize,
    seq: u32,
    hydrated: bool,
}

impl CaptureStoreState {
    const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            ram_bytes: 0,
            seq: 0,
            hydrated: false,
        }
    }
}

static CAPTURE_STORE: Mutex<CaptureStoreState> = Mutex::new(CaptureStoreState::new());

fn store_lock() -> MutexGuard<'static, CaptureStoreState> {
    CAPTURE_STORE.lock().unwrap_or_else(|e| e.into_inner())
}

fn unique_name(prefix: &str, ext: &str, seq: u32) -> String {
    let rtc = power::rtc_utc();
    if rtc.year >= 2020 && (1..=12).contains(&rtc.month) && (1..=31).contains(&rtc.day) {
        format!(
            "{prefix}-{:04}-{:02}-{:02}-{:02}{:02}{:02}-{seq:03}.{ext}",
            rtc.year, rtc.month, rtc.day, rtc.hour, rtc.minute, rtc.second
        )
    } else {
        let secs = cpu::now_nanos() / 1_000_000_000;
        format!("{prefix}-t{secs:06}-{seq:03}.{ext}")
    }
}

fn try_persist_bytes(kind: &str, name: &str, bytes: &[u8]) -> Result<String, String> {
    let data_vols = fat32::data_volume_infos();
    let esp_free = fat32::esp_free_bytes();
    let target = choose_capture_target(&data_vols, esp_free, kind, name, bytes.len() as u64)
        .map_err(String::from)?;
    fat32::write_file_verified(
        &target.full_path,
        bytes,
        MAX_SINGLE_CAPTURE_BYTES,
        target.min_free_reserve,
    )
    .map_err(String::from)?;
    Ok(target.full_path)
}

/// Scans persisted `Pictures/Screenshots` and `Videos/Recordings` on mounted writable storage
/// once lazily so captures survive reboot without loading multi-megabyte media into RAM.
pub fn ensure_hydrated() {
    {
        let st = store_lock();
        if st.hydrated {
            return;
        }
    }
    let mut roots = Vec::new();
    for vol in fat32::data_volume_infos() {
        roots.push(vol.mount);
    }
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
                });
            }
        }
    }

    let mut st = store_lock();
    if st.hydrated {
        return;
    }
    st.hydrated = true;
    for item in discovered {
        if !st.entries.iter().any(|e| e.name.eq_ignore_ascii_case(&item.name)) {
            st.entries.push_back(item);
        }
    }
}

/// Returns the active CranOS storage root description (or `None` when RAM-only).
pub fn active_storage_root() -> Option<String> {
    let data_vols = fat32::data_volume_infos();
    let esp_free = fat32::esp_free_bytes();
    choose_capture_target(&data_vols, esp_free, "screenshot", "probe.png", 1024)
        .ok()
        .map(|t| t.root_dir)
}

/// Inserts a finished PNG, JPEG, or MP4 capture, writes it durably to CranOS storage with
/// readback verification when writable headroom exists, and retains a bounded RAM cache.
/// If durable persistence fails, the capture stays intact in RAM and `persisted_path` is `None`.
pub fn save_capture(
    prefix: &str,
    ext: &str,
    content_type: &'static str,
    kind: &'static str,
    bytes: Vec<u8>,
) -> Result<SavedCapture, String> {
    if bytes.is_empty() {
        return Err(String::from("Capture produced no bytes."));
    }
    if bytes.len() > MAX_SINGLE_CAPTURE_BYTES {
        return Err(format!(
            "Capture exceeds {} MiB limit.",
            MAX_SINGLE_CAPTURE_BYTES / (1024 * 1024)
        ));
    }
    ensure_hydrated();
    let name = {
        let mut st = store_lock();
        loop {
            st.seq = st.seq.wrapping_add(1);
            let cand = unique_name(prefix, ext, st.seq);
            if !st.entries.iter().any(|e| e.name.eq_ignore_ascii_case(&cand)) {
                break cand;
            }
        }
    };

    let size_bytes = bytes.len();
    let (persisted_path, persist_error) = match try_persist_bytes(kind, &name, &bytes) {
        Ok(path) => {
            kprintln!("[vr] persisted capture: {path} ({size_bytes} B)");
            (Some(path), None)
        }
        Err(err) => {
            kprintln!("[vr] capture kept in RAM only ({err}): {name} ({size_bytes} B)");
            (None, Some(err))
        }
    };

    let mut st = store_lock();
    // First evict RAM caches of already-persisted entries so unsaved RAM-only captures are kept.
    while st.ram_bytes.saturating_add(size_bytes) > MAX_STORE_BYTES {
        if let Some(entry) = st
            .entries
            .iter_mut()
            .find(|e| e.persisted_path.is_some() && e.bytes.is_some())
        {
            if let Some(buf) = entry.bytes.take() {
                st.ram_bytes = st.ram_bytes.saturating_sub(buf.len());
            }
            continue;
        }
        let Some(old) = st.entries.pop_front() else {
            break;
        };
        if let Some(buf) = old.bytes {
            st.ram_bytes = st.ram_bytes.saturating_sub(buf.len());
        }
    }
    st.ram_bytes = st.ram_bytes.saturating_add(size_bytes);
    st.entries.push_back(StoredCapture {
        name: name.clone(),
        content_type,
        kind,
        size_bytes,
        bytes: Some(bytes),
        persisted_path: persisted_path.clone(),
        persist_error: persist_error.clone(),
        created_ns: cpu::now_nanos(),
    });
    Ok(SavedCapture {
        name,
        bytes: size_bytes,
        persisted_path,
        persist_error,
    })
}

/// Captures the live desktop shadow framebuffer immediately as a lossless PNG, persists it,
/// and returns both the saved metadata and raw PNG bytes (for handoff to apps like `cranshot`).
pub fn capture_desktop_screenshot_with_bytes(prefix: &str) -> Result<(SavedCapture, Vec<u8>), String> {
    let (w, h, stride, fmt, pixels) =
        fb::snapshot_shadow_bytes().ok_or_else(|| String::from("Desktop framebuffer unavailable."))?;
    let png = encode_desktop_screenshot_png(w, h, stride, fmt, &pixels)?;
    let saved = save_capture(prefix, "png", "image/png", "screenshot", png.clone())?;
    Ok((saved, png))
}

/// Captures the live desktop shadow framebuffer immediately as a lossless PNG and stores it.
pub fn capture_desktop_screenshot_now() -> Result<SavedCapture, String> {
    capture_desktop_screenshot_with_bytes("cranvr-screenshot").map(|(saved, _)| saved)
}

/// Retries durable persistence for all captures currently held only in RAM.
pub fn retry_persist_pending_json() -> String {
    ensure_hydrated();
    let pending: Vec<(String, &'static str, Vec<u8>)> = {
        let st = store_lock();
        st.entries
            .iter()
            .filter_map(|e| {
                if e.persisted_path.is_none()
                    && let Some(ref bytes) = e.bytes
                {
                    Some((e.name.clone(), e.kind, bytes.clone()))
                } else {
                    None
                }
            })
            .collect()
    };

    let mut persisted_now = 0usize;
    let mut failed_now = 0usize;
    for (name, kind, bytes) in pending {
        match try_persist_bytes(kind, &name, &bytes) {
            Ok(path) => {
                persisted_now += 1;
                let mut st = store_lock();
                if let Some(entry) = st.entries.iter_mut().find(|e| e.name == name) {
                    entry.persisted_path = Some(path);
                    entry.persist_error = None;
                }
            }
            Err(err) => {
                failed_now += 1;
                let mut st = store_lock();
                if let Some(entry) = st.entries.iter_mut().find(|e| e.name == name) {
                    entry.persist_error = Some(err);
                }
            }
        }
    }
    serde_json::json!({
        "ok": failed_now == 0,
        "persisted": persisted_now,
        "failed": failed_now,
        "storage_root": active_storage_root(),
    })
    .to_string()
}

/// Returns a JSON listing of all stored captures (both durable and RAM-only) for `GET /vr/captures`.
pub fn list_captures_json() -> String {
    ensure_hydrated();
    let storage_root = active_storage_root();
    let st = store_lock();
    let mut ram_only_count = 0usize;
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
        "storage_root": storage_root,
        "total_bytes": st.ram_bytes,
        "limit_bytes": MAX_STORE_BYTES,
        "captures": items,
    })
    .to_string()
}

/// Retrieves one stored capture by exact sanitized filename for `GET /vr/captures/<name>`.
pub fn read_capture(name: &str) -> Option<(&'static str, Vec<u8>)> {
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
        .map(|bytes| (content_type, bytes))
}

pub fn capture_count() -> usize {
    ensure_hydrated();
    store_lock().entries.len()
}

pub fn ram_only_capture_count() -> usize {
    ensure_hydrated();
    store_lock()
        .entries
        .iter()
        .filter(|e| e.persisted_path.is_none())
        .count()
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

    /// Finalizes `moov`, persists the MP4 when writable storage exists, and returns `(saved, summary)`.
    pub fn finish_and_store(self) -> Result<(SavedCapture, Mp4Summary), String> {
        let prefix = self.prefix;
        let (summary, cursor) = self.writer.finish()?;
        let bytes = cursor.into_inner();
        let saved = save_capture(prefix, "mp4", "video/mp4", "video", bytes)?;
        Ok((saved, summary))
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
    Saved {
        kind: CaptureKind,
        origin: CaptureOrigin,
        saved: SavedCapture,
    },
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
                match save_capture(tx.prefix, tx.ext, tx.content_type, kind_str, tx.data) {
                    Ok(saved) => Some(ClientCaptureNotice::Saved {
                        kind: tx.kind,
                        origin: tx.origin,
                        saved,
                    }),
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
