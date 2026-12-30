use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::personal_volume::{
    DEFAULT_VOLUME_RESERVE_BYTES, MAX_SINGLE_PERSONAL_FILE_BYTES, NamespaceHandle,
    PersonalVolumeBackend, PersonalVolumeError, PersonalVolumeStore,
};

use crate::sync::SpinMutex;
use crate::{cpu, fat32};

pub(super) struct Fat32PersonalBackend {
    root: String,
}

impl Fat32PersonalBackend {
    fn new(root: String) -> Self {
        Self { root }
    }
}

impl PersonalVolumeBackend for Fat32PersonalBackend {
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str> {
        fat32::ensure_dir(abs_path)
    }

    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str> {
        fat32::write_blob_file(abs_path, data, MAX_SINGLE_PERSONAL_FILE_BYTES)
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

    fn volume_free_bytes(&mut self) -> Result<u64, &'static str> {
        fat32::volume_free_bytes(&self.root)
    }
}

static PERSONAL_STORE: SpinMutex<Option<PersonalVolumeStore>> = SpinMutex::new(None);

pub(super) fn with_store<R>(
    f: impl FnOnce(
        &mut PersonalVolumeStore,
        &mut Fat32PersonalBackend,
    ) -> Result<R, PersonalVolumeError>,
) -> Result<R, PersonalVolumeError> {
    let root =
        fat32::preferred_data_mount().ok_or(PersonalVolumeError::NoSeparatePersonalVolume)?;
    let mut backend = Fat32PersonalBackend::new(root.clone());
    let mut guard = PERSONAL_STORE.lock();
    let needs_init = match guard.as_ref() {
        Some(existing) => existing.volume_root() != root,
        None => true,
    };
    if needs_init {
        let nonce = cpu::now_nanos().max(1);
        let hydrated =
            PersonalVolumeStore::hydrate(&mut backend, &root, DEFAULT_VOLUME_RESERVE_BYTES, nonce)?;
        *guard = Some(hydrated);
    }
    let store = guard
        .as_mut()
        .ok_or(PersonalVolumeError::NoSeparatePersonalVolume)?;
    f(store, &mut backend)
}

pub(super) fn make_handle(
    root: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
) -> NamespaceHandle {
    NamespaceHandle {
        volume_root: String::from(root),
        namespace: String::from(handle_ns),
        token,
        generation,
    }
}

pub(super) fn push_u64(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0usize;
    while value > 0 {
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i] as char);
    }
}
