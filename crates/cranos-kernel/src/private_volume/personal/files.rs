use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::personal_volume::{PersonalVolumeError, write_namespace_list_json_into};
use cranos_runtime::vram_layout::push_json_escaped;

use super::store::{make_handle, push_u64, with_store};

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
