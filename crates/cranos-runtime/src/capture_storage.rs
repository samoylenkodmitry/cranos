//! Storage routing, free-space headroom policy, FAT32 8.3 short-name disambiguation, and
//! durable-confirm RAM staging lifecycle for CranOS captures (`Pictures/Screenshots` and
//! `Videos/Recordings`).

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::work_state::{
    DocumentWork, EvictionPlan, SaveOutcome, SaveToken, WorkState, plan_ram_eviction,
};

/// Minimum free space strictly preserved on the boot EFI System Partition so media captures
/// can never starve kernel A/B slots, boot metadata, or rescue configuration files.
pub const ESP_CAPTURE_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;

/// Minimum free space preserved on dedicated CranOS writable FAT32 data volumes.
pub const DATA_VOLUME_HEADROOM_BYTES: u64 = 8 * 1024 * 1024;

/// Bounded RAM staging budget for captures awaiting persistence or fast serving.
pub const MAX_CAPTURE_STORE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum allowed size of a single screenshot, cutout, recording, or synced capture.
pub const MAX_SINGLE_CAPTURE_BYTES: usize = 96 * 1024 * 1024;

/// Relative subdirectory for persistent screenshots and cutouts.
pub const SCREENSHOTS_SUBDIR: &str = "Pictures/Screenshots";

/// Relative subdirectory for persistent video recordings.
pub const RECORDINGS_SUBDIR: &str = "Videos/Recordings";

/// Summary of one mounted writable FAT32 storage volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WritableVolumeInfo {
    pub mount: String,
    pub label: String,
    pub disk_idx: usize,
    pub part_num: usize,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub is_esp: bool,
}

/// Resolved durable destination for one capture file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureTarget {
    pub mount: String,
    pub root_dir: String,
    pub subdir: &'static str,
    pub full_dir: String,
    pub full_path: String,
    pub min_free_reserve: u64,
    pub is_esp: bool,
}

/// Returns `true` when `name` is a safe single-segment capture filename.
pub fn is_safe_capture_filename(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && trimmed == name
        && trimmed.len() <= 120
        && trimmed != "."
        && trimmed != ".."
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains("..")
        && !trimmed.bytes().any(|b| b < 0x20 || b == 0x7F)
}

/// Maps a capture kind (`"video"`, `"recording"`, `"screenshot"`, `"cutout"`) to its user-visible
/// subdirectory (`Videos/Recordings` vs `Pictures/Screenshots`).
pub fn capture_subdir(kind: &str) -> &'static str {
    if kind.eq_ignore_ascii_case("video") || kind.eq_ignore_ascii_case("recording") {
        RECORDINGS_SUBDIR
    } else {
        SCREENSHOTS_SUBDIR
    }
}

/// Returns `(kind, content_type)` for a persisted file discovered during storage hydration.
pub fn classify_capture_file(name: &str, from_recordings_dir: bool) -> Option<(&'static str, &'static str)> {
    if !is_safe_capture_filename(name) {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".bak") {
        return None;
    }
    if lower.ends_with(".mp4") {
        Some(("video", "video/mp4"))
    } else if lower.ends_with(".png") {
        let kind = if lower.contains("cutout") || lower.starts_with("cranshot") {
            "cutout"
        } else {
            "screenshot"
        };
        Some((kind, "image/png"))
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        Some(("screenshot", "image/jpeg"))
    } else if from_recordings_dir && lower.ends_with(".mkv") {
        Some(("video", "video/x-matroska"))
    } else {
        None
    }
}

fn is_preferred_cranos_label(label: &str) -> bool {
    let up = label.trim().to_ascii_uppercase();
    matches!(up.as_str(), "CRANOS" | "CRANOS_DATA" | "CRANOSDATA")
}

/// Chooses the durable storage destination for a capture of `payload_bytes`.
///
/// Selection priority:
/// 1. Dedicated writable non-ESP FAT32 volume labeled `CRANOS` / `CRANOS_DATA` / `CRANOSDATA`
///    with at least `payload_bytes + DATA_VOLUME_HEADROOM_BYTES` free.
/// 2. Any other mounted writable non-ESP FAT32 data volume with the largest free space meeting
///    `payload_bytes + DATA_VOLUME_HEADROOM_BYTES`.
/// 3. Fallback to `/esp/CRANOS/...` ONLY when the boot ESP keeps strictly at least
///    `ESP_CAPTURE_HEADROOM_BYTES` (128 MiB) free after the write.
pub fn choose_capture_target(
    data_volumes: &[WritableVolumeInfo],
    esp_free_bytes: Option<u64>,
    kind: &str,
    file_name: &str,
    payload_bytes: u64,
) -> Result<CaptureTarget, &'static str> {
    if !is_safe_capture_filename(file_name) {
        return Err("invalid capture filename");
    }
    let subdir = capture_subdir(kind);
    let data_need = payload_bytes.saturating_add(DATA_VOLUME_HEADROOM_BYTES);

    let preferred = data_volumes
        .iter()
        .filter(|v| !v.is_esp && is_preferred_cranos_label(&v.label) && v.free_bytes >= data_need)
        .max_by_key(|v| v.free_bytes);

    let chosen_data = preferred.or_else(|| {
        data_volumes
            .iter()
            .filter(|v| !v.is_esp && v.free_bytes >= data_need)
            .max_by_key(|v| v.free_bytes)
    });

    if let Some(vol) = chosen_data {
        let mount = vol.mount.trim_end_matches('/');
        let full_dir = format!("{mount}/{subdir}");
        let full_path = format!("{full_dir}/{file_name}");
        return Ok(CaptureTarget {
            mount: String::from(mount),
            root_dir: String::from(mount),
            subdir,
            full_dir,
            full_path,
            min_free_reserve: DATA_VOLUME_HEADROOM_BYTES,
            is_esp: false,
        });
    }

    let esp_need = payload_bytes.saturating_add(ESP_CAPTURE_HEADROOM_BYTES);
    if esp_free_bytes.is_some_and(|free| free >= esp_need) {
        let root_dir = String::from("/esp/CRANOS");
        let full_dir = format!("{root_dir}/{subdir}");
        let full_path = format!("{full_dir}/{file_name}");
        return Ok(CaptureTarget {
            mount: String::from("/esp"),
            root_dir,
            subdir,
            full_dir,
            full_path,
            min_free_reserve: ESP_CAPTURE_HEADROOM_BYTES,
            is_esp: true,
        });
    }

    Err("no writable CranOS storage with required free headroom")
}

/// Returns `true` if `name` fits strict uppercase/clean FAT32 8.3 naming without LFN entries.
pub fn is_strict_83(name: &str) -> bool {
    if name.is_empty() || name.contains(' ') {
        return false;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => (name, ""),
    };
    !stem.is_empty()
        && stem.len() <= 8
        && ext.len() <= 3
        && !stem.contains('.')
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && ext
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Builds a FAT32 8.3 short name that does not collide with any entry in `existing_short_names`.
pub fn make_unique_short_name(name: &str, existing_short_names: &[[u8; 11]]) -> [u8; 11] {
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => (name, ""),
    };
    let clean_stem: Vec<u8> = stem
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    let mut ext3 = [b' '; 3];
    let mut ei = 0usize;
    for b in ext.bytes() {
        if ei >= 3 {
            break;
        }
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            ext3[ei] = b.to_ascii_uppercase();
            ei += 1;
        }
    }

    if is_strict_83(name) && !clean_stem.is_empty() && clean_stem.len() <= 8 {
        let mut exact = [b' '; 11];
        exact[..clean_stem.len()].copy_from_slice(&clean_stem);
        exact[8..11].copy_from_slice(&ext3);
        if !existing_short_names.contains(&exact) {
            return exact;
        }
    }

    for n in 1u32..=999_999 {
        let mut suffix_buf = [0u8; 8];
        let suffix = format_tilde_suffix(n, &mut suffix_buf);
        let max_prefix = 8usize.saturating_sub(suffix.len());
        let mut cand = [b' '; 11];
        let prefix_len = clean_stem.len().min(max_prefix);
        if prefix_len > 0 {
            cand[..prefix_len].copy_from_slice(&clean_stem[..prefix_len]);
        } else if max_prefix > 0 {
            cand[0] = b'F';
        }
        let start = if prefix_len > 0 { prefix_len } else { max_prefix.min(1) };
        let copy_len = suffix.len().min(8 - start);
        cand[start..start + copy_len].copy_from_slice(&suffix[..copy_len]);
        cand[8..11].copy_from_slice(&ext3);
        if !existing_short_names.contains(&cand) {
            return cand;
        }
    }

    // Fallback (unreachable unless >999,999 colliding entries exist in one directory).
    let mut fallback = [b' '; 11];
    fallback[..8].copy_from_slice(b"CRANOS~9");
    fallback[8..11].copy_from_slice(&ext3);
    fallback
}

fn format_tilde_suffix(mut n: u32, buf: &mut [u8; 8]) -> &[u8] {
    let mut digits = [0u8; 7];
    let mut len = 0usize;
    while n > 0 && len < digits.len() {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    buf[0] = b'~';
    for i in 0..len {
        buf[1 + i] = digits[len - 1 - i];
    }
    &buf[..1 + len]
}

// ============================================================================
// Durable-Confirm Capture Store & Bounded RAM Staging
// ============================================================================

/// Outcome of storing a capture: distinguishes confirmed durable persistence from RAM-only fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedCaptureNote {
    pub name: String,
    pub bytes: usize,
    pub persisted_path: Option<String>,
    pub persist_error: Option<String>,
}

impl SavedCaptureNote {
    /// Formats a user-facing confirmation with destination path or honest RAM-only status.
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

/// Completion result returned by the storage backend for one staged capture write attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureSaveOutcome {
    /// Confirmed durable write and readback verification at `path`.
    Durable(String),
    /// No writable persistent destination met required headroom (`reason` explains why).
    Volatile(String),
    /// Persistent write or verification failed (`reason` explains why).
    Failed(String),
}

/// Staged or retried capture awaiting asynchronous durable storage confirmation.
#[derive(Clone, Debug)]
pub struct PendingCapture {
    pub name: String,
    pub kind: &'static str,
    pub content_type: &'static str,
    pub bytes: Arc<Vec<u8>>,
    pub token: SaveToken,
}

/// One capture tracked by [`CaptureStore`].
#[derive(Clone, Debug)]
pub struct CaptureEntry {
    pub name: String,
    pub content_type: &'static str,
    pub kind: &'static str,
    pub size_bytes: usize,
    pub bytes: Option<Arc<Vec<u8>>>,
    pub persisted_path: Option<String>,
    pub persist_error: Option<String>,
    pub created_ns: u64,
    work: DocumentWork,
    in_flight: bool,
}

impl CaptureEntry {
    /// Current durability [`WorkState`] for this capture (`Unsaved` until durably confirmed).
    pub fn work_state(&self) -> WorkState {
        self.work.state()
    }

    /// Returns `true` only after durable write confirmation set a destination path.
    pub fn is_persisted(&self) -> bool {
        self.persisted_path.is_some()
    }

    /// Returns `true` while an active storage job is currently writing or retrying this capture.
    pub fn is_in_flight(&self) -> bool {
        self.in_flight
    }
}

/// Bounded RAM staging queue and durable-confirm state machine for CranOS captures.
pub struct CaptureStore {
    entries: VecDeque<CaptureEntry>,
    ram_bytes: usize,
    max_store_bytes: usize,
    max_single_bytes: usize,
    seq: u32,
    next_work_id: u64,
    hydrated: bool,
}

impl Default for CaptureStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CaptureStore {
    /// Creates an empty capture store with the default 128 MiB RAM staging budget.
    pub const fn new() -> Self {
        Self::with_limits(MAX_CAPTURE_STORE_BYTES, MAX_SINGLE_CAPTURE_BYTES)
    }

    /// Creates an empty capture store with explicit RAM budget limits.
    pub const fn with_limits(max_store_bytes: usize, max_single_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            ram_bytes: 0,
            max_store_bytes,
            max_single_bytes,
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

    /// Allocates a collision-free capture filename inside the current store index.
    pub fn alloc_unique_name(&mut self, mut make_name: impl FnMut(u32) -> String) -> String {
        loop {
            self.seq = self.seq.wrapping_add(1);
            let name = make_name(self.seq);
            if is_safe_capture_filename(&name)
                && !self
                    .entries
                    .iter()
                    .any(|e| e.name.eq_ignore_ascii_case(&name))
            {
                return name;
            }
        }
    }

    /// Stages a finished screenshot, cutout, recording, or synced headset capture in RAM and
    /// issues a one-shot [`SaveToken`] for background persistence.
    ///
    /// - Starts in [`WorkState::Unsaved`] until [`Self::complete_save`] receives
    ///   [`CaptureSaveOutcome::Durable`].
    /// - Evicts RAM bytes **only** from durably [`WorkState::Saved`] entries under budget pressure.
    /// - Refuses admission rather than evicting any existing [`WorkState::Unsaved`] entry.
    pub fn stage_capture(
        &mut self,
        file_name: String,
        content_type: &'static str,
        kind: &'static str,
        bytes: Vec<u8>,
        created_ns: u64,
    ) -> Result<PendingCapture, String> {
        if bytes.is_empty() {
            return Err(String::from("Capture produced no bytes."));
        }
        if bytes.len() > self.max_single_bytes {
            return Err(format!(
                "Capture exceeds {} MiB limit.",
                self.max_single_bytes / (1024 * 1024)
            ));
        }
        if !is_safe_capture_filename(&file_name) {
            return Err(String::from("Invalid capture filename."));
        }
        if self
            .entries
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case(&file_name))
        {
            return Err(String::from("Capture filename already exists."));
        }

        let size_bytes = bytes.len();
        let summary: Vec<(WorkState, usize)> = self
            .entries
            .iter()
            .map(|e| (e.work.state(), e.bytes.as_ref().map_or(0, |b| b.len())))
            .collect();
        match plan_ram_eviction(&summary, size_bytes, self.max_store_bytes) {
            EvictionPlan::DropSavedCaches(indices) => {
                for idx in indices {
                    if let Some(entry) = self.entries.get_mut(idx)
                        && let Some(buf) = entry.bytes.take()
                    {
                        self.ram_bytes = self.ram_bytes.saturating_sub(buf.len());
                    }
                }
            }
            EvictionPlan::PreserveUnsaved => {
                return Err(String::from(
                    "Capture memory is full with unsaved captures. Free disk space and save them first.",
                ));
            }
        }

        let shared = Arc::new(bytes);
        let work_id = self.alloc_work_id();
        let mut work = DocumentWork::new_unsaved(work_id);
        let token = work.begin_save();
        self.ram_bytes = self.ram_bytes.saturating_add(size_bytes);
        self.entries.push_back(CaptureEntry {
            name: file_name.clone(),
            content_type,
            kind,
            size_bytes,
            bytes: Some(Arc::clone(&shared)),
            persisted_path: None,
            persist_error: None,
            created_ns,
            work,
            in_flight: true,
        });
        Ok(PendingCapture {
            name: file_name,
            kind,
            content_type,
            bytes: shared,
            token,
        })
    }

    /// Renames `current_name` after an on-disk collision (`fat32::EXISTS`), keeping the filename
    /// within the 120-character safety limit and invalidating hydration so the pre-existing on-disk
    /// file will be discovered on the next listing.
    pub fn rename_on_collision(&mut self, current_name: &str) -> Result<String, &'static str> {
        if !self.entries.iter().any(|e| e.name == current_name) {
            return Err("capture entry not found");
        }
        let (stem, ext) = current_name.rsplit_once('.').unwrap_or((current_name, "png"));
        let raw_base = strip_collision_seq_suffix(stem);
        // Reserve space for `-{seq}.{ext}` within the 120-char filename budget.
        let max_base = 120usize.saturating_sub(ext.len() + 12);
        let base = truncate_ascii_prefix(raw_base, max_base.max(1));

        let mut next_name = String::new();
        for _ in 0..1024 {
            self.seq = self.seq.wrapping_add(1);
            let cand = format!("{base}-{:03}.{ext}", self.seq);
            if is_safe_capture_filename(&cand)
                && !self
                    .entries
                    .iter()
                    .any(|e| e.name.eq_ignore_ascii_case(&cand))
            {
                next_name = cand;
                break;
            }
        }
        if next_name.is_empty() {
            return Err("could not allocate unique capture name");
        }
        if let Some(entry) = self.entries.iter_mut().find(|e| e.name == current_name) {
            entry.name = next_name.clone();
        }
        self.hydrated = false;
        Ok(next_name)
    }

    /// Applies one save attempt outcome to the matching entry ONLY if `token` is still active.
    ///
    /// Transitions [`WorkState`] to [`WorkState::Saved`] strictly on [`CaptureSaveOutcome::Durable`].
    /// Failed or volatile attempts leave pending RAM bytes intact in [`WorkState::Unsaved`] for retry.
    pub fn complete_save(
        &mut self,
        name: &str,
        token: SaveToken,
        outcome: CaptureSaveOutcome,
    ) -> SavedCaptureNote {
        let idx = self
            .entries
            .iter()
            .position(|e| e.work.instance_id() == token.instance_id)
            .or_else(|| self.entries.iter().position(|e| e.name == name));
        let entry = idx.and_then(|i| self.entries.get_mut(i));

        let Some(entry) = entry else {
            return match outcome {
                CaptureSaveOutcome::Durable(path) => SavedCaptureNote {
                    name: String::from(name),
                    bytes: 0,
                    persisted_path: Some(path),
                    persist_error: None,
                },
                CaptureSaveOutcome::Volatile(err) | CaptureSaveOutcome::Failed(err) => {
                    SavedCaptureNote {
                        name: String::from(name),
                        bytes: 0,
                        persisted_path: None,
                        persist_error: Some(err),
                    }
                }
            };
        };

        let work_outcome = match &outcome {
            CaptureSaveOutcome::Durable(_) => SaveOutcome::Durable,
            CaptureSaveOutcome::Volatile(_) => SaveOutcome::Volatile,
            CaptureSaveOutcome::Failed(_) => SaveOutcome::Failed,
        };
        if !entry.work.finish_save(token, work_outcome) {
            return SavedCaptureNote {
                name: entry.name.clone(),
                bytes: entry.size_bytes,
                persisted_path: entry.persisted_path.clone(),
                persist_error: entry.persist_error.clone(),
            };
        }

        entry.in_flight = false;
        match outcome {
            CaptureSaveOutcome::Durable(path) => {
                entry.persisted_path = Some(path);
                entry.persist_error = None;
            }
            CaptureSaveOutcome::Volatile(reason) | CaptureSaveOutcome::Failed(reason) => {
                entry.persisted_path = None;
                entry.persist_error = Some(reason);
            }
        }
        SavedCaptureNote {
            name: entry.name.clone(),
            bytes: entry.size_bytes,
            persisted_path: entry.persisted_path.clone(),
            persist_error: entry.persist_error.clone(),
        }
    }

    /// Starts fresh [`SaveToken`] attempts for every RAM-only capture that is not already in flight.
    pub fn begin_retries(&mut self) -> Vec<PendingCapture> {
        let mut out = Vec::new();
        for entry in &mut self.entries {
            if entry.persisted_path.is_some() || entry.in_flight {
                continue;
            }
            let Some(bytes) = entry.bytes.as_ref().map(Arc::clone) else {
                continue;
            };
            let token = entry.work.begin_save();
            entry.in_flight = true;
            out.push(PendingCapture {
                name: entry.name.clone(),
                kind: entry.kind,
                content_type: entry.content_type,
                bytes,
                token,
            });
        }
        out
    }

    /// Merges persisted captures discovered on disk (`(name, kind, content_type, size_bytes, full_path)`).
    pub fn hydrate_discovered(
        &mut self,
        items: Vec<(String, &'static str, &'static str, usize, String)>,
    ) {
        self.hydrated = true;
        for (name, kind, content_type, size_bytes, persisted_path) in items {
            if self
                .entries
                .iter()
                .any(|e| e.name.eq_ignore_ascii_case(&name))
            {
                continue;
            }
            let work_id = self.alloc_work_id();
            self.entries.push_back(CaptureEntry {
                name,
                content_type,
                kind,
                size_bytes,
                bytes: None,
                persisted_path: Some(persisted_path),
                persist_error: None,
                created_ns: 0,
                work: DocumentWork::new_clean(work_id),
                in_flight: false,
            });
        }
    }

    /// Aggregate [`WorkState`] across all captures (empty store returns [`WorkState::Unknown`]).
    pub fn work_state(&self) -> WorkState {
        WorkState::combine(self.entries.iter().map(CaptureEntry::work_state))
    }

    /// Number of tracked captures not yet durably persisted on disk.
    pub fn ram_only_count(&self) -> usize {
        self.entries.iter().filter(|e| !e.is_persisted()).count()
    }

    /// Total cached/staged capture bytes currently held in RAM.
    pub const fn ram_bytes(&self) -> usize {
        self.ram_bytes
    }

    /// Configured RAM budget in bytes.
    pub const fn limit_bytes(&self) -> usize {
        self.max_store_bytes
    }

    /// Whether on-disk capture hydration has run since the last invalidation.
    pub const fn is_hydrated(&self) -> bool {
        self.hydrated
    }

    /// Invalidates cached hydration state (e.g. if a new external file appears on disk).
    pub fn invalidate_hydration(&mut self) {
        self.hydrated = false;
    }

    /// Ordered queue of tracked capture entries.
    pub fn entries(&self) -> &VecDeque<CaptureEntry> {
        &self.entries
    }

    /// Returns the newest tracked entry matching exact filename `name`.
    pub fn find_by_name(&self, name: &str) -> Option<&CaptureEntry> {
        self.entries.iter().rev().find(|e| e.name == name)
    }
}

fn strip_collision_seq_suffix(stem: &str) -> &str {
    if let Some((prefix, tail)) = stem.rsplit_once('-')
        && !prefix.is_empty()
        && tail.len() >= 3
        && tail.len() <= 6
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        prefix
    } else {
        stem
    }
}

fn truncate_ascii_prefix(s: &str, max_len: usize) -> &str {
    if s.len() <= max_len {
        return s;
    }
    let mut end = max_len;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}
