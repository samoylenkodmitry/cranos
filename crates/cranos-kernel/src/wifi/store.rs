use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::wifi::profile::{MAX_WIFI_STORE_BYTES, WifiProfile, WifiProfileStore};

use crate::{fat32, kprintln};

/// Kernel-reserved private Wi-Fi credential store path.
///
/// Public file APIs (HTTP `/fs`, `/esp/*`, LLM `esp` tool, and desktop Files app)
/// explicitly deny reads/writes and strip this filename from listings via
/// [`is_restricted_secret_path`]. Connections default to RAM-only unless the user
/// explicitly opts in to saving credentials (`save = true`).
const WIFI_KEY_PATH: &str = "/esp/EFI/cranos/WIFI.KEY";
const WIFI_KEY_BAK_PATH: &str = "/esp/EFI/cranos/WIFI.KEY.BAK";

/// Returns `true` if `path` refers to a kernel-reserved Wi-Fi credential file (or backup).
/// Used to enforce access denial across all public file listing/read/write endpoints.
pub fn is_restricted_secret_path(path: &str) -> bool {
    let trimmed = path.trim().trim_end_matches('/');
    let mut saw_sensitive = false;
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        let upper = seg.to_ascii_uppercase();
        if upper == "WIFI.KEY"
            || upper == "WIFI.KEY.BAK"
            || upper == "WIFI.DAT"
            || upper == "WIFI.DAT.BAK"
            || upper.starts_with("WIFI.KEY.")
            || upper.starts_with("WIFI.DAT.")
        {
            saw_sensitive = true;
            break;
        }
    }
    saw_sensitive
}

/// Restores persisted pre-derived Wi-Fi profiles (never raw passphrases).
/// Falls back automatically to `.BAK` if the primary file is missing or fails CRC32 verification.
pub fn restore_profiles() -> WifiProfileStore {
    for path in [WIFI_KEY_PATH, WIFI_KEY_BAK_PATH] {
        let Ok(raw) = fat32::read_file(path, MAX_WIFI_STORE_BYTES + 1) else {
            continue;
        };
        match WifiProfileStore::decode(&raw) {
            Ok(store) => {
                if !store.profiles().is_empty() {
                    kprintln!(
                        "[wifi] Restored {} saved profile(s) from private store",
                        store.profiles().len()
                    );
                }
                return store;
            }
            Err(err) => {
                kprintln!("[wifi] Ignoring corrupt profile store ({err}); checking backup");
            }
        }
    }
    WifiProfileStore::new()
}

/// Atomically persists the CRC32-protected profile store via `fat32::write_file_safe`
/// (CoW temp write + `.BAK` retention + readback verification).
pub fn persist_profiles(store: &WifiProfileStore) -> Result<(), String> {
    let encoded = store.encode().map_err(String::from)?;
    fat32::write_file_safe(WIFI_KEY_PATH, &encoded)
        .map(|_| ())
        .map_err(String::from)
}

/// Helper returning redacted summaries `(ssid, security_str, auto_connect)` without exposing PSKs.
pub fn redacted_summaries(store: &WifiProfileStore) -> Vec<(String, &'static str, bool)> {
    store
        .profiles()
        .iter()
        .map(|p: &WifiProfile| (p.ssid.clone(), p.credentials.kind_str(), p.auto_connect))
        .collect()
}
