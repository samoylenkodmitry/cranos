use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::pkg_shared_homes::{
    MAX_REVISION_PAYLOAD_BYTES, PkgSharedHomesStore, PkgStoreBackend, PkgStoreError,
    TrustedCatalogEntry,
};

use crate::sync::SpinMutex;
use crate::{fat32, live_window};

pub(super) struct Fat32PkgBackend;

impl PkgStoreBackend for Fat32PkgBackend {
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str> {
        fat32::ensure_dir(abs_path)
    }

    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str> {
        fat32::write_blob_file(abs_path, data, MAX_REVISION_PAYLOAD_BYTES)
    }

    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
        fat32::read_file(abs_path, max_bytes)
    }

    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str> {
        fat32::remove_file_sync(abs_path)
    }

    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str> {
        fat32::list_dir(abs_path)
    }
}

static PKG_STORE: SpinMutex<Option<PkgSharedHomesStore>> = SpinMutex::new(None);

pub(super) fn live_trusted_catalog() -> Vec<TrustedCatalogEntry> {
    let entries = live_window::catalog();
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries.iter() {
        out.push(TrustedCatalogEntry {
            image: String::from(entry.image()),
            program: String::from(entry.program()),
            label: entry.label.clone(),
            share_group: entry.share_group.clone(),
            home_dir: entry.home_dir.clone(),
        });
    }
    out
}

pub(super) fn with_store<R>(
    f: impl FnOnce(&mut PkgSharedHomesStore, &mut Fat32PkgBackend) -> Result<R, PkgStoreError>,
) -> Result<R, PkgStoreError> {
    let root = fat32::preferred_data_mount().ok_or(PkgStoreError::NoStorageVolume)?;
    let trusted = live_trusted_catalog();
    let mut backend = Fat32PkgBackend;
    let mut guard = PKG_STORE.lock();
    let needs_init = match guard.as_ref() {
        Some(existing) => existing.volume_root() != root,
        None => true,
    };
    if needs_init {
        let hydrated = PkgSharedHomesStore::hydrate(&mut backend, &root, trusted)?;
        *guard = Some(hydrated);
    } else if let Some(existing) = guard.as_mut() {
        existing.set_trusted_catalog(trusted);
    }
    let store = guard.as_mut().ok_or(PkgStoreError::NoStorageVolume)?;
    f(store, &mut backend)
}
