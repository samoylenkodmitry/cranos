use alloc::string::String;

use cranos_runtime::personal_volume::{
    PersonalVolumeBackend, PersonalVolumeError, write_unavailable_status_json_into,
};
use cranos_runtime::vram_layout::push_json_escaped;

use super::store::{push_u64, with_store};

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
