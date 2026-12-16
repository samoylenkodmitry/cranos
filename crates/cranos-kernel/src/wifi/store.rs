use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};
use cranos_runtime::wifi::storage::{self, WifiStoreIo};

use crate::{fat32, kprintln};

pub use cranos_runtime::wifi::storage::{
    is_restricted_secret_path, is_restricted_secret_write_path,
};

struct Fat32StoreIo;

impl WifiStoreIo for Fat32StoreIo {
    fn read_complete(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        fat32::read_complete(path, max_bytes).map_err(String::from)
    }

    fn write_safe(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        fat32::write_file_safe(path, data)
            .map(|_| ())
            .map_err(String::from)
    }
}

/// Restores persisted pre-derived Wi-Fi profiles (never raw passphrases).
/// Falls back automatically to the canonical backup (`WIFI.BAK`) if the primary file
/// (`WIFI.KEY`) is missing or fails CRC32 verification.
pub fn restore_profiles() -> WifiProfileStore {
    let io = Fat32StoreIo;
    let (store, note) = storage::restore_profiles_from(&io);
    if let Some(msg) = note {
        kprintln!("[wifi] Profile store: {msg}");
    } else if !store.profiles().is_empty() {
        kprintln!(
            "[wifi] Restored {} saved profile(s) from private store",
            store.profiles().len()
        );
    }
    store
}

/// Stages an upsert and commits `store` only after durable ESP persistence succeeds.
pub fn stage_upsert(store: &mut WifiProfileStore, profile: WifiProfile) -> Result<(), String> {
    let mut io = Fat32StoreIo;
    storage::stage_upsert(store, &mut io, profile)
}

/// Stages a removal, scrubs the canonical backup so forgotten profiles cannot resurrect on
/// fallback, and commits `store` only after durable ESP persistence succeeds.
pub fn stage_forget(store: &mut WifiProfileStore, ssid: &str) -> Result<bool, String> {
    let mut io = Fat32StoreIo;
    storage::stage_forget(store, &mut io, ssid)
}

/// Helper returning redacted summaries `(ssid, security_str, auto_connect)` without exposing PSKs.
pub fn redacted_summaries(store: &WifiProfileStore) -> Vec<(String, &'static str, bool)> {
    store
        .profiles()
        .iter()
        .map(|p: &WifiProfile| (p.ssid.clone(), p.credentials.kind_str(), p.auto_connect))
        .collect()
}
