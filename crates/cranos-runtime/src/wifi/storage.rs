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

/// Returns `true` if `path` refers to the private Wi-Fi credential store, its canonical backup
/// (`WIFI.BAK`), legacy/reserved credential filenames (`WIFI.KEY.*`, `WIFI.DAT*`), OR any
/// filename whose implicit safe-write backup (`backup_file_name(seg)`) collides with `WIFI.BAK`.
pub fn is_restricted_secret_path(path: &str) -> bool {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    let canonical_bak = wifi_backup_file_name();
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        let upper = seg.to_ascii_uppercase();
        if upper == WIFI_STORE_FILE_NAME
            || upper == canonical_bak
            || upper.starts_with("WIFI.KEY.")
            || upper == "WIFI.DAT"
            || upper.starts_with("WIFI.DAT.")
            || backup_file_name(seg) == canonical_bak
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

/// Stages a removal on a cloned store, persists and scrubs the canonical backup so the forgotten
/// profile cannot resurrect on fallback, and commits `store` only after persistence succeeds.
pub fn stage_forget(
    store: &mut WifiProfileStore,
    io: &mut impl WifiStoreIo,
    ssid: &str,
) -> Result<bool, String> {
    let mut staged = store.clone();
    let removed = staged.remove(ssid);
    if !removed {
        return Ok(false);
    }
    persist_profiles_to(io, &staged, true)?;
    *store = staged;
    Ok(true)
}
