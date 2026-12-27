#![forbid(unsafe_code)]
//! Storage routing, free-space headroom policy, FAT32 8.3 short-name disambiguation, and
//! durable-confirm RAM staging lifecycle for CranOS captures (`Pictures/Screenshots` and
//! `Videos/Recordings`).

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::work_state::{DocumentWork, SaveOutcome, SaveToken, WorkState};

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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaptureTarget {
    pub mount: String,
    pub root_dir: String,
    pub subdir: &'static str,
    pub full_dir: String,
    pub full_path: String,
    pub min_free_reserve: u64,
    pub is_esp: bool,
}

fn ends_with_ascii_ignore_case(s: &str, suffix: &[u8]) -> bool {
    s.len() >= suffix.len() && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

fn starts_with_ascii_ignore_case(s: &str, prefix: &[u8]) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn contains_ascii_ignore_case(haystack: &str, needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .as_bytes()
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
}

/// Returns `true` when `name` is a safe single-segment capture filename.
pub fn is_safe_capture_filename(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 120
        || bytes[0] <= b' '
        || bytes[bytes.len() - 1] <= b' '
        || name == "."
        || name == ".."
    {
        return false;
    }
    let mut prev_dot = false;
    for &b in bytes {
        if b < 0x20 || b == 0x7F || b == b'/' || b == b'\\' {
            return false;
        }
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else {
            prev_dot = false;
        }
    }
    trimmed_ws_only_check(name)
}

fn trimmed_ws_only_check(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.len() == s.len()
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
pub fn classify_capture_file(
    name: &str,
    from_recordings_dir: bool,
) -> Option<(&'static str, &'static str)> {
    if !is_safe_capture_filename(name) {
        return None;
    }
    if ends_with_ascii_ignore_case(name, b".bak") {
        return None;
    }
    if ends_with_ascii_ignore_case(name, b".mp4") {
        Some(("video", "video/mp4"))
    } else if ends_with_ascii_ignore_case(name, b".png") {
        let kind = if contains_ascii_ignore_case(name, b"cutout")
            || starts_with_ascii_ignore_case(name, b"cranshot")
        {
            "cutout"
        } else {
            "screenshot"
        };
        Some((kind, "image/png"))
    } else if ends_with_ascii_ignore_case(name, b".jpg")
        || ends_with_ascii_ignore_case(name, b".jpeg")
    {
        Some(("screenshot", "image/jpeg"))
    } else if from_recordings_dir && ends_with_ascii_ignore_case(name, b".mkv") {
        Some(("video", "video/x-matroska"))
    } else {
        None
    }
}

fn is_preferred_cranos_label(label: &str) -> bool {
    let trimmed = label.trim();
    trimmed.eq_ignore_ascii_case("CRANOS")
        || trimmed.eq_ignore_ascii_case("CRANOS_DATA")
        || trimmed.eq_ignore_ascii_case("CRANOSDATA")
}

/// Resolves the durable storage destination for `payload_bytes` in place inside `out` with zero
/// heap allocations once `out` has capacity (`out` is untouched on error).
pub fn choose_capture_target_into(
    data_volumes: &[WritableVolumeInfo],
    esp_free_bytes: Option<u64>,
    kind: &str,
    file_name: &str,
    payload_bytes: u64,
    out: &mut CaptureTarget,
) -> Result<(), &'static str> {
    if !is_safe_capture_filename(file_name) {
        return Err("invalid capture filename");
    }
    let subdir = capture_subdir(kind);
    let data_need = payload_bytes.saturating_add(DATA_VOLUME_HEADROOM_BYTES);

    let mut preferred: Option<&WritableVolumeInfo> = None;
    let mut fallback: Option<&WritableVolumeInfo> = None;
    for v in data_volumes {
        if v.is_esp || v.free_bytes < data_need {
            continue;
        }
        if is_preferred_cranos_label(&v.label)
            && preferred.is_none_or(|best| v.free_bytes > best.free_bytes)
        {
            preferred = Some(v);
        }
        if fallback.is_none_or(|best| v.free_bytes > best.free_bytes) {
            fallback = Some(v);
        }
    }
    let chosen_data = preferred.or(fallback);

    if let Some(vol) = chosen_data {
        let mount = vol.mount.trim_end_matches('/');
        out.mount.clear();
        out.mount.push_str(mount);
        out.root_dir.clear();
        out.root_dir.push_str(mount);
        out.subdir = subdir;
        out.full_dir.clear();
        out.full_dir.push_str(mount);
        out.full_dir.push('/');
        out.full_dir.push_str(subdir);
        out.full_path.clear();
        out.full_path.push_str(&out.full_dir);
        out.full_path.push('/');
        out.full_path.push_str(file_name);
        out.min_free_reserve = DATA_VOLUME_HEADROOM_BYTES;
        out.is_esp = false;
        return Ok(());
    }

    let esp_need = payload_bytes.saturating_add(ESP_CAPTURE_HEADROOM_BYTES);
    if esp_free_bytes.is_some_and(|free| free >= esp_need) {
        out.mount.clear();
        out.mount.push_str("/esp");
        out.root_dir.clear();
        out.root_dir.push_str("/esp/CRANOS");
        out.subdir = subdir;
        out.full_dir.clear();
        out.full_dir.push_str("/esp/CRANOS/");
        out.full_dir.push_str(subdir);
        out.full_path.clear();
        out.full_path.push_str(&out.full_dir);
        out.full_path.push('/');
        out.full_path.push_str(file_name);
        out.min_free_reserve = ESP_CAPTURE_HEADROOM_BYTES;
        out.is_esp = true;
        return Ok(());
    }

    Err("no writable CranOS storage with required free headroom")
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
    let mut target = CaptureTarget::default();
    choose_capture_target_into(
        data_volumes,
        esp_free_bytes,
        kind,
        file_name,
        payload_bytes,
        &mut target,
    )?;
    Ok(target)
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
    let (strict_83, clean_stem, stem_len, ext3) = {
        let mut strict = !name.is_empty()
            && !stem.is_empty()
            && stem.len() <= 8
            && ext.len() <= 3
            && !stem.contains('.');
        let mut clean = [b' '; 8];
        let mut sl = 0usize;
        for b in stem.bytes() {
            let ok = b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
            strict &= ok;
            if ok {
                if sl < 8 {
                    clean[sl] = b.to_ascii_uppercase();
                }
                sl += 1;
            }
        }
        let mut e3 = [b' '; 3];
        let mut ei = 0usize;
        for b in ext.bytes() {
            let ok = b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
            strict &= ok;
            if ok && ei < 3 {
                e3[ei] = b.to_ascii_uppercase();
                ei += 1;
            }
        }
        (strict, clean, sl, e3)
    };

    if strict_83 && stem_len > 0 && stem_len <= 8 {
        let mut exact = [b' '; 11];
        exact[..stem_len].copy_from_slice(&clean_stem[..stem_len]);
        exact[8..11].copy_from_slice(&ext3);
        if !existing_short_names.contains(&exact) {
            return exact;
        }
    }

    let capped_stem_len = stem_len.min(8);
    for n in 1u32..=999_999 {
        let mut suffix_buf = [0u8; 8];
        let suffix = format_tilde_suffix(n, &mut suffix_buf);
        let max_prefix = 8usize.saturating_sub(suffix.len());
        let mut cand = [b' '; 11];
        let prefix_len = capped_stem_len.min(max_prefix);
        if prefix_len > 0 {
            cand[..prefix_len].copy_from_slice(&clean_stem[..prefix_len]);
        } else if max_prefix > 0 {
            cand[0] = b'F';
        }
        let start = if prefix_len > 0 {
            prefix_len
        } else {
            max_prefix.min(1)
        };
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedCaptureNote {
    pub name: String,
    pub bytes: usize,
    pub persisted_path: Option<String>,
    pub persist_error: Option<String>,
}

impl SavedCaptureNote {
    /// Writes the user-facing confirmation into `out` with zero heap allocations once `out` has
    /// capacity.
    pub fn write_user_note(&self, verb: &str, out: &mut String) {
        out.clear();
        if let Some(ref path) = self.persisted_path {
            out.push_str(verb);
            out.push_str(": ");
            out.push_str(path);
        } else if let Some(ref err) = self.persist_error {
            out.push_str("RAM only (");
            out.push_str(err);
            out.push_str("): ");
            out.push_str(&self.name);
        } else {
            out.push_str("RAM only: ");
            out.push_str(&self.name);
        }
    }

    /// Formats a user-facing confirmation with destination path or honest RAM-only status.
    pub fn user_note(&self, verb: &str) -> String {
        let cap = if let Some(ref path) = self.persisted_path {
            verb.len() + 2 + path.len()
        } else if let Some(ref err) = self.persist_error {
            13 + err.len() + self.name.len()
        } else {
            10 + self.name.len()
        };
        let mut out = String::with_capacity(cap);
        self.write_user_note(verb, &mut out);
        out
    }
}

/// Borrowed completion result returned by storage backends for zero-allocation confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureSaveOutcomeRef<'a> {
    /// Confirmed durable write and readback verification at `path`.
    Durable(&'a str),
    /// No writable persistent destination met required headroom (`reason` explains why).
    Volatile(&'a str),
    /// Persistent write or verification failed (`reason` explains why).
    Failed(&'a str),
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

    /// Formats a collision-free capture filename directly into `out` with zero heap allocations
    /// once `out` has capacity.
    pub fn alloc_unique_name_into(
        &mut self,
        out: &mut String,
        mut fill: impl FnMut(u32, &mut String),
    ) {
        loop {
            self.seq = self.seq.wrapping_add(1);
            out.clear();
            fill(self.seq, out);
            if is_safe_capture_filename(out)
                && !self
                    .entries
                    .iter()
                    .any(|e| e.name.eq_ignore_ascii_case(out))
            {
                return;
            }
        }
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
            let mut msg = String::with_capacity(40);
            msg.push_str("Capture exceeds ");
            crate::notices::push_u64_dec(&mut msg, (self.max_single_bytes / (1024 * 1024)) as u64);
            msg.push_str(" MiB limit.");
            return Err(msg);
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
        if self.ram_bytes.saturating_add(size_bytes) > self.max_store_bytes {
            // Check whether dropping Saved caches suffices before mutating any entry.
            let mut sim_used = self.ram_bytes;
            for entry in &self.entries {
                if sim_used.saturating_add(size_bytes) <= self.max_store_bytes {
                    break;
                }
                if entry.work.state() == WorkState::Saved
                    && let Some(ref b) = entry.bytes
                {
                    sim_used = sim_used.saturating_sub(b.len());
                }
            }
            if sim_used.saturating_add(size_bytes) > self.max_store_bytes {
                return Err(String::from(
                    "Capture memory is full with unsaved captures. Free disk space and save them first.",
                ));
            }
            for entry in &mut self.entries {
                if self.ram_bytes.saturating_add(size_bytes) <= self.max_store_bytes {
                    break;
                }
                if entry.work.state() == WorkState::Saved
                    && let Some(buf) = entry.bytes.take()
                {
                    self.ram_bytes = self.ram_bytes.saturating_sub(buf.len());
                }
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

    /// Renames `current_name` after an on-disk collision (`fat32::EXISTS`) into `out`, reusing
    /// `out` capacity with zero intermediate heap allocations (`out` is untouched on error).
    pub fn rename_on_collision_into(
        &mut self,
        current_name: &str,
        out: &mut String,
    ) -> Result<(), &'static str> {
        let Some(target_idx) = self.entries.iter().position(|e| e.name == current_name) else {
            return Err("capture entry not found");
        };
        let (stem, ext) = current_name
            .rsplit_once('.')
            .unwrap_or((current_name, "png"));
        let raw_base = strip_collision_seq_suffix(stem);
        // Reserve space for `-{seq}.{ext}` within the 120-char filename budget.
        let max_base = 120usize.saturating_sub(ext.len() + 12);
        let base = truncate_ascii_prefix(raw_base, max_base.max(1));

        out.clear();
        out.reserve(base.len() + ext.len() + 12);
        let mut found = false;
        for _ in 0..1024 {
            self.seq = self.seq.wrapping_add(1);
            out.clear();
            out.push_str(base);
            out.push('-');
            push_u32_min3(out, self.seq);
            out.push('.');
            out.push_str(ext);
            if is_safe_capture_filename(out)
                && !self
                    .entries
                    .iter()
                    .any(|e| e.name.eq_ignore_ascii_case(out))
            {
                found = true;
                break;
            }
        }
        if !found {
            out.clear();
            return Err("could not allocate unique capture name");
        }
        if let Some(entry) = self.entries.get_mut(target_idx) {
            entry.name.clear();
            entry.name.push_str(out);
        }
        self.hydrated = false;
        Ok(())
    }

    /// Renames `current_name` after an on-disk collision (`fat32::EXISTS`), keeping the filename
    /// within the 120-character safety limit and invalidating hydration so the pre-existing on-disk
    /// file will be discovered on the next listing.
    pub fn rename_on_collision(&mut self, current_name: &str) -> Result<String, &'static str> {
        let mut out = String::new();
        self.rename_on_collision_into(current_name, &mut out)?;
        Ok(out)
    }

    fn finish_save_common(
        &mut self,
        name: &str,
        token: SaveToken,
        work_outcome: SaveOutcome,
        out: &mut SavedCaptureNote,
        apply: impl FnOnce(&mut Option<String>, &mut Option<String>),
    ) {
        let idx = self
            .entries
            .iter()
            .position(|e| e.work.instance_id() == token.instance_id)
            .or_else(|| self.entries.iter().position(|e| e.name == name));
        let Some(entry) = idx.and_then(|i| self.entries.get_mut(i)) else {
            out.name.clear();
            out.name.push_str(name);
            out.bytes = 0;
            apply(&mut out.persisted_path, &mut out.persist_error);
            return;
        };

        if !entry.work.finish_save(token, work_outcome) {
            set_note_from_entry(out, entry);
            return;
        }

        entry.in_flight = false;
        apply(&mut entry.persisted_path, &mut entry.persist_error);
        set_note_from_entry(out, entry);
    }

    /// Applies one borrowed save attempt outcome to the matching entry ONLY if `token` is still
    /// active, reusing string capacities inside both the entry and `out` (zero heap allocations
    /// in steady state).
    pub fn complete_save_ref_into(
        &mut self,
        name: &str,
        token: SaveToken,
        outcome: CaptureSaveOutcomeRef<'_>,
        out: &mut SavedCaptureNote,
    ) {
        let work_outcome = match outcome {
            CaptureSaveOutcomeRef::Durable(_) => SaveOutcome::Durable,
            CaptureSaveOutcomeRef::Volatile(_) => SaveOutcome::Volatile,
            CaptureSaveOutcomeRef::Failed(_) => SaveOutcome::Failed,
        };
        self.finish_save_common(
            name,
            token,
            work_outcome,
            out,
            |persisted, err| match outcome {
                CaptureSaveOutcomeRef::Durable(path) => {
                    set_note_str(persisted, Some(path));
                    *err = None;
                }
                CaptureSaveOutcomeRef::Volatile(reason) | CaptureSaveOutcomeRef::Failed(reason) => {
                    *persisted = None;
                    set_note_str(err, Some(reason));
                }
            },
        );
    }

    /// Applies one save attempt outcome to the matching entry ONLY if `token` is still active,
    /// writing the result into `out` and reusing `out`'s existing string capacities.
    pub fn complete_save_into(
        &mut self,
        name: &str,
        token: SaveToken,
        outcome: CaptureSaveOutcome,
        out: &mut SavedCaptureNote,
    ) {
        let work_outcome = match &outcome {
            CaptureSaveOutcome::Durable(_) => SaveOutcome::Durable,
            CaptureSaveOutcome::Volatile(_) => SaveOutcome::Volatile,
            CaptureSaveOutcome::Failed(_) => SaveOutcome::Failed,
        };
        self.finish_save_common(
            name,
            token,
            work_outcome,
            out,
            |persisted, err| match outcome {
                CaptureSaveOutcome::Durable(path) => {
                    *persisted = Some(path);
                    *err = None;
                }
                CaptureSaveOutcome::Volatile(reason) | CaptureSaveOutcome::Failed(reason) => {
                    *persisted = None;
                    *err = Some(reason);
                }
            },
        );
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
        let mut out = SavedCaptureNote::default();
        self.complete_save_into(name, token, outcome, &mut out);
        out
    }

    /// Collects fresh [`SaveToken`] attempts for every RAM-only capture not already in flight into
    /// `out` (`out` is cleared first, reusing outer vector capacity).
    pub fn begin_retries_into(&mut self, out: &mut Vec<PendingCapture>) {
        out.clear();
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
    }

    /// Starts fresh [`SaveToken`] attempts for every RAM-only capture that is not already in flight.
    pub fn begin_retries(&mut self) -> Vec<PendingCapture> {
        let mut out = Vec::new();
        self.begin_retries_into(&mut out);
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

    /// Explicitly discards one unsaved RAM-only capture by exact filename to free RAM budget.
    ///
    /// Refuses to discard captures that are missing, currently in flight, or already persisted.
    pub fn discard_unsaved(&mut self, name: &str) -> Result<usize, &'static str> {
        if !is_safe_capture_filename(name) {
            return Err("invalid capture filename");
        }
        let Some(pos) = self.entries.iter().rposition(|e| e.name == name) else {
            return Err("capture not found");
        };
        if self.entries[pos].in_flight {
            return Err("capture save is in progress");
        }
        if self.entries[pos].is_persisted() {
            return Err("capture is already persisted on disk");
        }
        let Some(removed) = self.entries.remove(pos) else {
            return Err("capture not found");
        };
        let freed = removed.bytes.as_ref().map_or(0, |b| b.len());
        self.ram_bytes = self.ram_bytes.saturating_sub(freed);
        Ok(freed)
    }

    /// Returns the newest tracked entry matching exact filename `name`.
    pub fn find_by_name(&self, name: &str) -> Option<&CaptureEntry> {
        self.entries.iter().rev().find(|e| e.name == name)
    }
}

/// Writes the user-visible CranVR capture destination and any pending RAM-only count into `out`.
pub fn write_storage_destination_summary(
    out: &mut String,
    root: Option<&str>,
    ram_only_count: usize,
) {
    out.clear();
    match root {
        Some(r) => {
            out.push_str("Saves to ");
            out.push_str(r);
            out.push('/');
            out.push_str(SCREENSHOTS_SUBDIR);
            out.push_str(" & ");
            out.push_str(RECORDINGS_SUBDIR);
            if ram_only_count > 0 {
                out.push_str(" (");
                crate::notices::push_u64_dec(out, ram_only_count as u64);
                out.push_str(" unsaved in RAM)");
            }
        }
        None => {
            out.push_str("RAM-only (no writable FAT32 storage with required free headroom)");
            if ram_only_count > 0 {
                out.push_str(" — ");
                crate::notices::push_u64_dec(out, ram_only_count as u64);
                out.push_str(" pending in RAM");
            }
        }
    }
}

fn set_note_str(dst: &mut Option<String>, src: Option<&str>) {
    match (dst, src) {
        (Some(buf), Some(s)) => {
            buf.clear();
            buf.push_str(s);
        }
        (dst @ None, Some(s)) => *dst = Some(String::from(s)),
        (dst, None) => *dst = None,
    }
}

fn set_note_from_entry(out: &mut SavedCaptureNote, entry: &CaptureEntry) {
    out.name.clear();
    out.name.push_str(&entry.name);
    out.bytes = entry.size_bytes;
    set_note_str(&mut out.persisted_path, entry.persisted_path.as_deref());
    set_note_str(&mut out.persist_error, entry.persist_error.as_deref());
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

fn push_u32_min3(out: &mut String, mut n: u32) {
    let mut digits = [0u8; 10];
    let mut len = 0usize;
    if n == 0 {
        digits[0] = b'0';
        len = 1;
    } else {
        while n > 0 {
            digits[len] = b'0' + (n % 10) as u8;
            n /= 10;
            len += 1;
        }
    }
    let pad = 3usize.saturating_sub(len);
    for _ in 0..pad {
        out.push('0');
    }
    for i in (0..len).rev() {
        out.push(digits[i] as char);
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
