//! Canonical private Wi-Fi credential store naming, access-control rules, atomic staging,
//! backup fallback, and forget-scrub persistence logic.
//!
//! Shared as the single source of truth between FAT32 backup naming (`fat32.rs`), public file
//! access filters (`/fs`, `/esp/*`, `esp_rescue`, Files app), and the kernel Wi-Fi service.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::wifi::profile::{MAX_WIFI_STORE_BYTES, WifiProfile, WifiProfileStore};

pub const WIFI_STORE_DIR: &str = "/esp/EFI/cranos";
pub const WIFI_STORE_FILE_NAME: &str = "WIFI.KEY";
pub const WIFI_STORE_PATH: &str = "/esp/EFI/cranos/WIFI.KEY";

/// Canonical `<STEM>.BAK` backup name rule shared by FAT32 safe writes and Wi-Fi store checks.
///
/// Mirrors `fat32::write_file_safe`: extracts the filename stem before the last `.`, keeps up to
/// 8 ASCII alphanumeric / `_` / `-` characters uppercased, and appends `.BAK` (or `RESCUE.BAK`
/// if the sanitized stem is empty).
pub fn backup_file_name(file_name: &str) -> String {
    let stem = match file_name.rsplit_once('.') {
        Some((s, _)) if !s.is_empty() => s,
        _ => file_name,
    };
    let clean: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(8)
        .collect();
    if clean.is_empty() {
        String::from("RESCUE.BAK")
    } else {
        format!("{}.BAK", clean.to_ascii_uppercase())
    }
}

/// Canonical backup filename for the private Wi-Fi credential store (`WIFI.BAK`).
pub fn wifi_backup_file_name() -> String {
    backup_file_name(WIFI_STORE_FILE_NAME)
}

/// Canonical full ESP path for the private Wi-Fi credential backup (`/esp/EFI/cranos/WIFI.BAK`).
pub fn wifi_backup_path() -> String {
    format!("{WIFI_STORE_DIR}/{}", wifi_backup_file_name())
}

fn is_real_credential_segment(seg: &str, canonical_bak: &str) -> bool {
    let upper = seg.to_ascii_uppercase();
    upper == WIFI_STORE_FILE_NAME
        || upper == canonical_bak
        || upper.starts_with("WIFI.KEY.")
        || upper == "WIFI.DAT"
        || upper.starts_with("WIFI.DAT.")
}

/// Normalizes an ESP-relative or `/esp*`-prefixed path into canonical path components,
/// matching `fat32::resolve_esp` prefix stripping and `.` / `..` resolution.
fn normalize_esp_components(path: &str) -> Vec<&str> {
    let mut trimmed = path.trim().trim_end_matches(['/', '\\']);
    let mut stripped_colon_prefix = false;
    // Strip `esp:` / `esp<digits>:` prefix (case-insensitive), matching `fat32::resolve_esp`.
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let lower = prefix.to_ascii_lowercase();
        if let Some(digits) = lower.strip_prefix("esp")
            && (digits.is_empty() || digits.bytes().all(|b| b.is_ascii_digit()))
        {
            trimmed = rest;
            stripped_colon_prefix = true;
        }
    }
    let had_leading_sep = trimmed.starts_with(['/', '\\']);
    let mut raw_parts: Vec<&str> = trimmed
        .split(['/', '\\'])
        .filter(|s| !s.is_empty())
        .collect();
    // Strip leading `/esp` or `/esp<digits>` mount prefix only when no `esp*:` prefix was stripped.
    if !stripped_colon_prefix
        && had_leading_sep
        && let Some(first) = raw_parts.first()
    {
        let lower = first.to_ascii_lowercase();
        if let Some(digits) = lower.strip_prefix("esp")
            && (digits.is_empty() || digits.bytes().all(|b| b.is_ascii_digit()))
        {
            raw_parts.remove(0);
        }
    }
    let mut stack: Vec<&str> = Vec::with_capacity(raw_parts.len());
    for seg in raw_parts {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    stack
}

/// Returns `true` if `path` refers to a private Wi-Fi credential store file (`WIFI.KEY`,
/// canonical backup `WIFI.BAK`, or legacy `WIFI.KEY.*` / `WIFI.DAT*`), or to another secret of a
/// boot volume: the HTTP token (`EFI/cranos/token`) and the secret for the addresses of opened files
/// (`document::SECRET_FILE_NAME`), each with its backup.
///
/// Used on reads, directory listings, and writes across all public file surfaces.
pub fn is_restricted_secret_path(path: &str) -> bool {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    let canonical_bak = wifi_backup_file_name();
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        if is_real_credential_segment(seg, &canonical_bak) {
            return true;
        }
    }
    is_secret_of_boot_volume(path)
}

/// Secrets in the folder `EFI/cranos` of a boot volume: the HTTP token, the password of the lock screen,
/// its wrong attempts and the secret for the addresses of opened files. Each one can have a backup.
const BOOT_VOLUME_SECRETS: [&str; 8] = [
    "token", "token.bak", "LOCK.KEY", "LOCK.BAK", "LOCKTRY.DAT", "LOCKTRY.BAK", crate::document::SECRET_FILE_NAME,
    "OPENED.BAK",
];

/// Another file with the name `token` stays open, so this test needs the folder. Linux removes dots
/// and spaces at the end of a FAT name.
fn is_secret_of_boot_volume(path: &str) -> bool {
    let parts = normalize_esp_components(path);
    let [.., efi, cranos, name] = parts.as_slice() else {
        return false;
    };
    let name = name.trim_end_matches(['.', ' ']);
    efi.eq_ignore_ascii_case("EFI")
        && cranos.eq_ignore_ascii_case("cranos")
        && BOOT_VOLUME_SECRETS.iter().any(|secret| name.eq_ignore_ascii_case(secret))
}

/// Returns `true` if writing to `path` would touch a private credential file directly OR create
/// an implicit FAT32 `<STEM>.BAK` backup that replaces a secret file in `/esp/EFI/cranos`.
///
/// Unrelated files outside `/esp/EFI/cranos` (for example `/esp/docs/WIFI.TXT`) are allowed.
pub fn is_restricted_secret_write_path(path: &str) -> bool {
    if is_restricted_secret_path(path) {
        return true;
    }
    let parts = normalize_esp_components(path);
    if parts.len() == 3
        && parts[0].eq_ignore_ascii_case("EFI")
        && parts[1].eq_ignore_ascii_case("cranos")
        && [wifi_backup_file_name().as_str(), "LOCK.BAK", "LOCKTRY.BAK"].contains(&backup_file_name(parts[2]).as_str())
    {
        return true;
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
    let bak_path = wifi_backup_path();
    let mut primary_err: Option<String> = None;
    for (idx, path) in [WIFI_STORE_PATH, bak_path.as_str()].into_iter().enumerate() {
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
                    Some(format!(
                        "restored {} profile(s) from canonical backup {}",
                        store.profiles().len(),
                        bak_path
                    ))
                } else {
                    None
                };
                return (store, note);
            }
            Err(err) => {
                if idx == 0 {
                    primary_err = Some(format!("primary store corrupt ({err})"));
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
        let bak_path = wifi_backup_path();
        io.write_safe(&bak_path, &encoded)?;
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
    let bak_path = wifi_backup_path();
    let mut staged = store.clone();
    let removed = staged.remove(ssid);
    if !removed {
        // Idempotent retry path: if `ssid` was already removed from primary (e.g. after a prior
        // partial backup-scrub failure and restart), scrub `WIFI.BAK` if it still holds `ssid`.
        if let Ok(raw_bak) = io.read_complete(&bak_path, MAX_WIFI_STORE_BYTES)
            && let Ok(bak_store) = WifiProfileStore::decode(&raw_bak)
            && bak_store.find(ssid).is_some()
        {
            let encoded = store.encode().map_err(String::from)?;
            io.write_safe(&bak_path, &encoded).map_err(|err| {
                format!("profile already absent from primary, but backup scrub ({bak_path}) failed: {err}")
            })?;
            return Ok(true);
        }
        return Ok(false);
    }
    let encoded = staged.encode().map_err(String::from)?;
    io.write_safe(WIFI_STORE_PATH, &encoded)?;
    // Primary commit is now durable on disk; update in-memory state to match primary before
    // attempting the backup scrub so RAM never diverges from what restart would restore.
    *store = staged;
    io.write_safe(&bak_path, &encoded).map_err(|err| {
        format!("removed profile from primary store, but backup scrub ({bak_path}) failed: {err}")
    })?;
    Ok(true)
}
