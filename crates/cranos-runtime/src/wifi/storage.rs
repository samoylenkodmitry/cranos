//! Canonical private Wi-Fi credential store naming, access-control rules, atomic staging,
//! backup fallback, and forget-scrub persistence logic.
//!
//! Shared as the single source of truth between FAT32 backup naming (`fat32.rs`), public file
//! access filters (`/fs`, `/esp/*`, `esp_rescue`, Files app), and the kernel Wi-Fi service.

use alloc::string::String;
use alloc::vec::Vec;

use crate::notices::push_u64_dec;
use crate::wifi::profile::{MAX_WIFI_STORE_BYTES, WifiProfile, WifiProfileStore};

pub const WIFI_STORE_DIR: &str = "/esp/EFI/cranos";
pub const WIFI_STORE_FILE_NAME: &str = "WIFI.KEY";
pub const WIFI_STORE_PATH: &str = "/esp/EFI/cranos/WIFI.KEY";
pub const WIFI_BACKUP_PATH: &str = "/esp/EFI/cranos/WIFI.BAK";
const WIFI_BACKUP_FILE_NAME: &str = "WIFI.BAK";
const MAX_INLINE_ESP_PARTS: usize = 8;

fn backup_name_buf(file_name: &str) -> ([u8; 12], usize) {
    let stem = match file_name.rsplit_once('.') {
        Some((s, _)) if !s.is_empty() => s,
        _ => file_name,
    };
    let mut out = [0u8; 12];
    let mut len = 0usize;
    for b in stem.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            out[len] = b.to_ascii_uppercase();
            len += 1;
            if len == 8 {
                break;
            }
        }
    }
    if len == 0 {
        let rescue = b"RESCUE.BAK";
        out[..rescue.len()].copy_from_slice(rescue);
        (out, rescue.len())
    } else {
        out[len..len + 4].copy_from_slice(b".BAK");
        (out, len + 4)
    }
}

/// Appends the canonical `<STEM>.BAK` backup name directly into `out` without clearing existing
/// content or allocating when `out` has capacity.
pub fn append_backup_file_name_into(file_name: &str, out: &mut String) {
    let (buf, len) = backup_name_buf(file_name);
    let s = core::str::from_utf8(&buf[..len]).unwrap_or("RESCUE.BAK");
    out.push_str(s);
}

/// Writes the canonical `<STEM>.BAK` backup name directly into `out` with zero allocations.
pub fn backup_file_name_into(file_name: &str, out: &mut String) {
    out.clear();
    append_backup_file_name_into(file_name, out);
}

/// Canonical `<STEM>.BAK` backup name rule shared by FAT32 safe writes and Wi-Fi store checks.
///
/// Mirrors `fat32::write_file_safe`: extracts the filename stem before the last `.`, keeps up to
/// 8 ASCII alphanumeric / `_` / `-` characters uppercased, and appends `.BAK` (or `RESCUE.BAK`
/// if the sanitized stem is empty).
pub fn backup_file_name(file_name: &str) -> String {
    let mut out = String::new();
    backup_file_name_into(file_name, &mut out);
    out
}

/// Canonical backup filename for the private Wi-Fi credential store (`WIFI.BAK`).
pub fn wifi_backup_file_name() -> String {
    String::from(WIFI_BACKUP_FILE_NAME)
}

/// Canonical full ESP path for the private Wi-Fi credential backup (`/esp/EFI/cranos/WIFI.BAK`).
pub fn wifi_backup_path() -> String {
    String::from(WIFI_BACKUP_PATH)
}

fn starts_with_ascii_ignore_case(s: &str, prefix: &[u8]) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn is_esp_mount_name(name: &str) -> bool {
    starts_with_ascii_ignore_case(name, b"esp")
        && name.as_bytes()[3..].iter().all(u8::is_ascii_digit)
}

fn is_real_credential_segment(seg: &str) -> bool {
    seg.eq_ignore_ascii_case(WIFI_STORE_FILE_NAME)
        || seg.eq_ignore_ascii_case(WIFI_BACKUP_FILE_NAME)
        || starts_with_ascii_ignore_case(seg, b"WIFI.KEY.")
        || seg.eq_ignore_ascii_case("WIFI.DAT")
        || starts_with_ascii_ignore_case(seg, b"WIFI.DAT.")
}

struct EspComponents<'a> {
    inline: [&'a str; MAX_INLINE_ESP_PARTS],
    len: usize,
    heap: Vec<&'a str>,
}

impl<'a> EspComponents<'a> {
    const fn new() -> Self {
        Self {
            inline: [""; MAX_INLINE_ESP_PARTS],
            len: 0,
            heap: Vec::new(),
        }
    }

    fn as_slice(&self) -> &[&'a str] {
        if self.heap.is_empty() {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }

    fn push(&mut self, seg: &'a str) {
        if self.heap.is_empty() && self.len < MAX_INLINE_ESP_PARTS {
            self.inline[self.len] = seg;
            self.len += 1;
        } else {
            if self.heap.is_empty() {
                self.heap.reserve(self.len + 4);
                self.heap.extend_from_slice(&self.inline[..self.len]);
            }
            self.heap.push(seg);
        }
    }

    fn pop(&mut self) {
        if self.heap.is_empty() {
            self.len = self.len.saturating_sub(1);
        } else {
            self.heap.pop();
        }
    }
}

// Normalizes an ESP-relative or `/esp*`-prefixed path into canonical path components,
// matching `fat32::resolve_esp` prefix stripping and `.` / `..` resolution.
fn normalize_esp_components(path: &str) -> EspComponents<'_> {
    let mut trimmed = path.trim().trim_end_matches(['/', '\\']);
    let mut stripped_colon_prefix = false;
    // Strip `esp:` / `esp<digits>:` prefix (case-insensitive), matching `fat32::resolve_esp`.
    if let Some((prefix, rest)) = trimmed.split_once(':')
        && is_esp_mount_name(prefix)
    {
        trimmed = rest;
        stripped_colon_prefix = true;
    }
    let had_leading_sep = trimmed.starts_with(['/', '\\']);
    let mut stack = EspComponents::new();
    let mut first = true;
    for seg in trimmed.split(['/', '\\']).filter(|s| !s.is_empty()) {
        // Strip leading `/esp` or `/esp<digits>` mount prefix only when no `esp*:` prefix was stripped.
        if first {
            first = false;
            if !stripped_colon_prefix && had_leading_sep && is_esp_mount_name(seg) {
                continue;
            }
        }
        match seg {
            "" | "." => {}
            ".." => stack.pop(),
            other => stack.push(other),
        }
    }
    stack
}

fn has_real_credential_segment(path: &str) -> bool {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    trimmed
        .split(['/', '\\'])
        .filter(|seg| !seg.is_empty() && *seg != "." && *seg != "..")
        .any(is_real_credential_segment)
}

/// Returns `true` if `path` refers to a private Wi-Fi credential store file (`WIFI.KEY`,
/// canonical backup `WIFI.BAK`, or legacy `WIFI.KEY.*` / `WIFI.DAT*`), or to one of the
/// [`BOOT_VOLUME_SECRETS`].
///
/// Used on reads, directory listings, and writes across all public file surfaces.
pub fn is_restricted_secret_path(path: &str) -> bool {
    if has_real_credential_segment(path) {
        return true;
    }
    contains_ascii_ignore_case(path.as_bytes(), b"efi")
        && boot_secret_matches(normalize_esp_components(path).as_slice())
}

pub(crate) fn is_restricted_secret_segments(segs: &[&str]) -> bool {
    if segs.iter().any(|seg| is_restricted_secret_path(seg)) {
        return true;
    }
    if segs.is_empty() {
        return false;
    }
    let clean = segs.iter().all(|seg| {
        !seg.is_empty()
            && *seg != "."
            && *seg != ".."
            && !seg.contains(['/', '\\', ':'])
            && seg.trim() == *seg
    });
    if clean {
        return boot_secret_matches(segs);
    }
    let joined_len: usize =
        segs.iter().map(|s| s.len()).sum::<usize>() + segs.len().saturating_sub(1);
    if joined_len <= 512 {
        let mut buf = [0u8; 512];
        let mut pos = 0usize;
        for (i, seg) in segs.iter().enumerate() {
            if i > 0 {
                buf[pos] = b'/';
                pos += 1;
            }
            let bytes = seg.as_bytes();
            buf[pos..pos + bytes.len()].copy_from_slice(bytes);
            pos += bytes.len();
        }
        if let Ok(joined) = core::str::from_utf8(&buf[..pos]) {
            return is_restricted_secret_path(joined);
        }
    }
    let joined = segs.join("/");
    !joined.is_empty() && is_restricted_secret_path(&joined)
}

// Secrets in the folder `EFI/cranos` of a boot volume: the HTTP token, the password of the lock screen,
// its wrong attempts, the keys of the saved memory, the secret for the addresses of opened files and the list
// of these files. Each one can have a backup.
const BOOT_VOLUME_SECRETS: [&str; 12] = [
    "token",
    "token.bak",
    "LOCK.KEY",
    "LOCK.BAK",
    "LOCKTRY.DAT",
    "LOCKTRY.BAK",
    "STORE.KEY",
    "STORE.BAK",
    crate::document::SECRET_FILE_NAME,
    "OPENED.BAK",
    crate::opened_files::STORE_FILE_NAME,
    "OPENLIST.BAK",
];

fn boot_secret_matches(parts: &[&str]) -> bool {
    let [.., efi, cranos, name] = parts else {
        return false;
    };
    let name = name.trim_end_matches(['.', ' ']);
    efi.eq_ignore_ascii_case("EFI")
        && cranos.eq_ignore_ascii_case("cranos")
        && BOOT_VOLUME_SECRETS
            .iter()
            .any(|secret| name.eq_ignore_ascii_case(secret))
}

/// Returns `true` if writing to `path` would touch a private credential file directly OR create
/// an implicit FAT32 `<STEM>.BAK` backup that replaces a secret file in `/esp/EFI/cranos`.
///
/// Unrelated files outside `/esp/EFI/cranos` (for example `/esp/docs/WIFI.TXT`) are allowed.
pub fn is_restricted_secret_write_path(path: &str) -> bool {
    if has_real_credential_segment(path) {
        return true;
    }
    if !contains_ascii_ignore_case(path.as_bytes(), b"efi") {
        return false;
    }
    let parts = normalize_esp_components(path);
    let slice = parts.as_slice();
    if boot_secret_matches(slice) {
        return true;
    }
    if let [efi, cranos, file] = slice
        && efi.eq_ignore_ascii_case("EFI")
        && cranos.eq_ignore_ascii_case("cranos")
    {
        let (buf, len) = backup_name_buf(file);
        let bak = &buf[..len];
        if bak == WIFI_BACKUP_FILE_NAME.as_bytes()
            || bak == b"LOCK.BAK"
            || bak == b"LOCKTRY.BAK"
            || bak == b"STORE.BAK"
        {
            return true;
        }
    }
    false
}

/// Storage I/O abstraction implemented by FAT32 ESP storage in the kernel and in-memory
/// synthetic filesystems in tests.
pub trait WifiStoreIo {
    fn read_complete(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String>;
    fn write_safe(&mut self, path: &str, data: &[u8]) -> Result<(), String>;
}

/// Restores pre-derived Wi-Fi profiles from the primary private store (`WIFI.KEY`), falling back
/// to the canonical backup (`WIFI.BAK`) if the primary file is missing or fails CRC/decode checks.
/// Returns `(store, diagnostic_note)`.
pub fn restore_profiles_from(io: &impl WifiStoreIo) -> (WifiProfileStore, Option<String>) {
    let mut primary_err: Option<String> = None;
    for (idx, path) in [WIFI_STORE_PATH, WIFI_BACKUP_PATH].into_iter().enumerate() {
        let raw = match io.read_complete(path, MAX_WIFI_STORE_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => {
                if idx == 0 {
                    primary_err = Some(err);
                }
                continue;
            }
        };
        match WifiProfileStore::decode(&raw) {
            Ok(store) => {
                let note = if idx == 1 {
                    let count = store.profiles().len() as u64;
                    let mut s = String::with_capacity(48 + WIFI_BACKUP_PATH.len());
                    s.push_str("restored ");
                    push_u64_dec(&mut s, count);
                    s.push_str(" profile(s) from canonical backup ");
                    s.push_str(WIFI_BACKUP_PATH);
                    Some(s)
                } else {
                    None
                };
                return (store, note);
            }
            Err(err) => {
                if idx == 0 {
                    let mut s = String::with_capacity(24 + err.len());
                    s.push_str("primary store corrupt (");
                    s.push_str(err);
                    s.push(')');
                    primary_err = Some(s);
                }
            }
        }
    }
    (WifiProfileStore::new(), primary_err)
}

/// Persists `store` to the primary private store (`WIFI.KEY`).
///
/// When `scrub_backup` is `true` (used on profile removal / `forget`), the canonical backup
/// (`WIFI.BAK`) is also updated with the exact post-forget bytes so a subsequent primary
/// corruption cannot resurrect removed profiles from the backup copy.
pub fn persist_profiles_to(
    io: &mut impl WifiStoreIo,
    store: &WifiProfileStore,
    scrub_backup: bool,
) -> Result<(), String> {
    let encoded = store.encode().map_err(String::from)?;
    io.write_safe(WIFI_STORE_PATH, &encoded)?;
    if scrub_backup {
        io.write_safe(WIFI_BACKUP_PATH, &encoded)?;
    }
    Ok(())
}

/// Stages an upsert on a cloned store and commits `store` only after durable persistence succeeds.
pub fn stage_upsert(
    store: &mut WifiProfileStore,
    io: &mut impl WifiStoreIo,
    profile: WifiProfile,
) -> Result<(), String> {
    let mut staged = store.clone();
    staged.upsert(profile).map_err(String::from)?;
    persist_profiles_to(io, &staged, false)?;
    *store = staged;
    Ok(())
}

/// Stages a removal on a cloned store, commits `*store` as soon as the primary `WIFI.KEY` write
/// succeeds so RAM stays consistent with disk, and scrubs the canonical backup (`WIFI.BAK`) so
/// the forgotten profile cannot resurrect on fallback.
///
/// If the primary write succeeds and the backup scrub fails, `*store` is updated to match the
/// committed primary and an explicit partial-failure error is returned. Retrying `stage_forget`
/// (even after a restart when `ssid` is already absent from `store`) inspects `WIFI.BAK` and
/// idempotently completes the backup scrub if `ssid` is still present there.
pub fn stage_forget(
    store: &mut WifiProfileStore,
    io: &mut impl WifiStoreIo,
    ssid: &str,
) -> Result<bool, String> {
    if store.find(ssid).is_none() {
        // Idempotent retry path: if `ssid` was already removed from primary (e.g. after a prior
        // partial backup-scrub failure and restart), scrub `WIFI.BAK` if it still holds `ssid`.
        if let Ok(raw_bak) = io.read_complete(WIFI_BACKUP_PATH, MAX_WIFI_STORE_BYTES)
            && let Ok(bak_store) = WifiProfileStore::decode(&raw_bak)
            && bak_store.find(ssid).is_some()
        {
            let encoded = store.encode().map_err(String::from)?;
            io.write_safe(WIFI_BACKUP_PATH, &encoded).map_err(|err| {
                let mut msg = String::with_capacity(72 + WIFI_BACKUP_PATH.len() + err.len());
                msg.push_str("profile already absent from primary, but backup scrub (");
                msg.push_str(WIFI_BACKUP_PATH);
                msg.push_str(") failed: ");
                msg.push_str(&err);
                msg
            })?;
            return Ok(true);
        }
        return Ok(false);
    }
    let mut staged = store.clone();
    let _ = staged.remove(ssid);
    let encoded = staged.encode().map_err(String::from)?;
    io.write_safe(WIFI_STORE_PATH, &encoded)?;
    // Primary commit is now durable on disk; update in-memory state to match primary before
    // attempting the backup scrub so RAM never diverges from what restart would restore.
    *store = staged;
    io.write_safe(WIFI_BACKUP_PATH, &encoded).map_err(|err| {
        let mut msg = String::with_capacity(68 + WIFI_BACKUP_PATH.len() + err.len());
        msg.push_str("removed profile from primary store, but backup scrub (");
        msg.push_str(WIFI_BACKUP_PATH);
        msg.push_str(") failed: ");
        msg.push_str(&err);
        msg
    })?;
    Ok(true)
}
