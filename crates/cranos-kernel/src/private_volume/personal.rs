//! Bare-metal kernel personal-data volume host bridging [`PersonalVolumeStore`] onto a dedicated
//! non-ESP writable FAT32 data volume (`/data0`, never `/esp*`).

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::personal_volume::{
    DEFAULT_VOLUME_RESERVE_BYTES, MAX_SINGLE_PERSONAL_FILE_BYTES, NamespaceHandle,
    PersonalVolumeBackend, PersonalVolumeError, PersonalVolumeStore,
    write_namespace_list_json_into, write_unavailable_status_json_into,
};
use cranos_runtime::vram_layout::push_json_escaped;

use crate::sync::SpinMutex;
use crate::{cpu, fat32};

struct Fat32PersonalBackend {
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

fn with_store<R>(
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

fn push_u64(out: &mut String, mut value: u64) {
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

pub(crate) fn status_json() -> (&'static str, String) {
    let mut out = String::with_capacity(512);
    match with_store(|store, backend| {
        let free = backend
            .volume_free_bytes()
            .map_err(PersonalVolumeError::IoError)?;
        store.write_status_json_into(&mut out, free);
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(PersonalVolumeError::NoSeparatePersonalVolume) => {
            write_unavailable_status_json_into(&mut out);
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn open_namespace_json(
    name: &str,
    quota_bytes: Option<u64>,
    max_files: Option<usize>,
) -> (&'static str, String) {
    let mut out = String::with_capacity(256);
    match with_store(|store, backend| {
        let handle = store.open_or_create_namespace(backend, name, quota_bytes, max_files)?;
        let summaries = store.namespace_summaries();
        let sum = summaries
            .iter()
            .find(|s| s.namespace == handle.namespace)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        out.push_str("{\"ok\":true,\"root\":\"");
        push_json_escaped(&mut out, &handle.volume_root);
        out.push_str("\",\"namespace\":\"");
        push_json_escaped(&mut out, &handle.namespace);
        out.push_str("\",\"token\":\"");
        push_u64(&mut out, handle.token);
        out.push_str("\",\"generation\":");
        push_u64(&mut out, handle.generation);
        out.push_str(",\"quota_bytes\":");
        push_u64(&mut out, sum.quota_bytes);
        out.push_str(",\"used_bytes\":");
        push_u64(&mut out, sum.used_bytes);
        out.push_str(",\"max_files\":");
        push_u64(&mut out, sum.max_files as u64);
        out.push_str(",\"file_count\":");
        push_u64(&mut out, sum.file_count as u64);
        out.push_str("}\n");
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn set_quota_json(
    namespace: Option<&str>,
    quota_bytes: Option<u64>,
    max_files: Option<usize>,
    volume_quota_bytes: Option<u64>,
) -> (&'static str, String) {
    let mut out = String::with_capacity(256);
    match with_store(|store, backend| {
        if let Some(vq) = volume_quota_bytes {
            store.set_volume_quota(backend, vq)?;
        }
        let ns_sum = if let Some(ns) = namespace {
            if !ns.is_empty() {
                Some(store.set_namespace_quota(backend, ns, quota_bytes, max_files)?)
            } else {
                None
            }
        } else {
            None
        };
        out.push_str("{\"ok\":true,\"volume_quota_bytes\":");
        push_u64(&mut out, store.volume_quota_bytes());
        out.push_str(",\"volume_used_bytes\":");
        push_u64(&mut out, store.total_used_bytes());
        if let Some(s) = ns_sum {
            out.push_str(",\"namespace\":\"");
            push_json_escaped(&mut out, &s.namespace);
            out.push_str("\",\"quota_bytes\":");
            push_u64(&mut out, s.quota_bytes);
            out.push_str(",\"used_bytes\":");
            push_u64(&mut out, s.used_bytes);
            out.push_str(",\"max_files\":");
            push_u64(&mut out, s.max_files as u64);
        }
        out.push_str("}\n");
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

fn make_handle(root: &str, handle_ns: &str, token: u64, generation: u64) -> NamespaceHandle {
    NamespaceHandle {
        volume_root: String::from(root),
        namespace: String::from(handle_ns),
        token,
        generation,
    }
}

pub(crate) fn write_file_json(
    target_ns: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
    rel_path: &str,
    data: &[u8],
) -> (&'static str, String) {
    let mut out = String::with_capacity(256);
    match with_store(|store, backend| {
        let handle = make_handle(store.volume_root(), handle_ns, token, generation);
        let rcpt = store.write_file(backend, &handle, target_ns, rel_path, data)?;
        out.push_str("{\"ok\":true,\"root\":\"");
        push_json_escaped(&mut out, &rcpt.volume_root);
        out.push_str("\",\"namespace\":\"");
        push_json_escaped(&mut out, &rcpt.namespace);
        out.push_str("\",\"path\":\"");
        push_json_escaped(&mut out, &rcpt.rel_path);
        out.push_str("\",\"full_path\":\"");
        push_json_escaped(&mut out, &rcpt.full_path);
        out.push_str("\",\"bytes\":");
        push_u64(&mut out, rcpt.bytes_written);
        out.push_str(",\"used_bytes\":");
        push_u64(&mut out, rcpt.namespace_used_bytes);
        out.push_str(",\"quota_bytes\":");
        push_u64(&mut out, rcpt.namespace_quota_bytes);
        out.push_str(",\"volume_used_bytes\":");
        push_u64(&mut out, rcpt.volume_used_bytes);
        out.push_str(",\"volume_quota_bytes\":");
        push_u64(&mut out, rcpt.volume_quota_bytes);
        out.push_str("}\n");
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn read_file_bytes(
    target_ns: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
    rel_path: &str,
) -> Result<Vec<u8>, (&'static str, String)> {
    with_store(|store, backend| {
        let handle = make_handle(store.volume_root(), handle_ns, token, generation);
        store.read_file(backend, &handle, target_ns, rel_path)
    })
    .map_err(|err| {
        let mut out = String::with_capacity(192);
        err.write_json_into(&mut out);
        (err.http_status(), out)
    })
}

pub(crate) fn list_files_json(
    target_ns: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
) -> (&'static str, String) {
    let mut out = String::with_capacity(256);
    match with_store(|store, _backend| {
        let handle = make_handle(store.volume_root(), handle_ns, token, generation);
        let files = store.list_files(&handle, target_ns)?;
        let summaries = store.namespace_summaries();
        let sum = summaries
            .iter()
            .find(|s| s.namespace == target_ns)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        write_namespace_list_json_into(
            &mut out,
            target_ns,
            &files,
            sum.used_bytes,
            sum.quota_bytes,
        );
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn delete_file_json(
    target_ns: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
    rel_path: &str,
) -> (&'static str, String) {
    let mut out = String::with_capacity(192);
    match with_store(|store, backend| {
        let handle = make_handle(store.volume_root(), handle_ns, token, generation);
        let rcpt = store.delete_file(backend, &handle, target_ns, rel_path)?;
        out.push_str("{\"ok\":true,\"deleted\":true,\"namespace\":\"");
        push_json_escaped(&mut out, &rcpt.namespace);
        out.push_str("\",\"path\":\"");
        push_json_escaped(&mut out, &rcpt.rel_path);
        out.push_str("\",\"freed_bytes\":");
        push_u64(&mut out, rcpt.freed_bytes);
        out.push_str(",\"used_bytes\":");
        push_u64(&mut out, rcpt.namespace_used_bytes);
        out.push_str(",\"volume_used_bytes\":");
        push_u64(&mut out, rcpt.volume_used_bytes);
        out.push_str("}\n");
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn rename_file_json(
    target_ns: &str,
    handle_ns: &str,
    token: u64,
    generation: u64,
    from_rel: &str,
    to_rel: &str,
) -> (&'static str, String) {
    let mut out = String::with_capacity(192);
    match with_store(|store, backend| {
        let handle = make_handle(store.volume_root(), handle_ns, token, generation);
        store.rename_file(backend, &handle, target_ns, from_rel, to_rel)?;
        out.push_str("{\"ok\":true,\"renamed\":true,\"namespace\":\"");
        push_json_escaped(&mut out, target_ns);
        out.push_str("\",\"from\":\"");
        push_json_escaped(&mut out, from_rel);
        out.push_str("\",\"to\":\"");
        push_json_escaped(&mut out, to_rel);
        out.push_str("\"}\n");
        Ok(())
    }) {
        Ok(()) => ("200 OK", out),
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}
