use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::pkg_shared_homes::push_sha256_hex;
use cranos_runtime::vram_layout::push_json_escaped;

use super::json::push_u64;
use super::store::with_store;

pub(crate) fn home_write_json(app_id: &str, rel_path: &str, data: &[u8]) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    match with_store(|store, backend| store.write_active_home_file(backend, app_id, rel_path, data))
    {
        Ok(receipt) => {
            out.push_str("{\"ok\":true,\"app_id\":\"");
            push_json_escaped(&mut out, &receipt.app_id);
            out.push_str("\",\"home_id\":\"");
            push_json_escaped(&mut out, receipt.home_id.as_str());
            out.push_str("\",\"home_mode\":\"");
            out.push_str(receipt.mode.kind_str());
            out.push_str("\",\"path\":\"");
            push_json_escaped(&mut out, &receipt.rel_path);
            out.push_str("\",\"abs_path\":\"");
            push_json_escaped(&mut out, &receipt.abs_path);
            out.push_str("\",\"bytes\":");
            push_u64(&mut out, receipt.bytes as u64);
            out.push_str(",\"sha256\":\"");
            push_sha256_hex(&mut out, &receipt.sha256);
            out.push_str("\"}");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}

pub(crate) fn home_read_bytes(
    app_id: &str,
    rel_path: &str,
) -> Result<Vec<u8>, (&'static str, String)> {
    match with_store(|store, backend| store.read_active_home_file(backend, app_id, rel_path)) {
        Ok((_, bytes)) => Ok(bytes),
        Err(err) => {
            let mut out = String::with_capacity(160);
            err.write_json_into(&mut out);
            Err((err.http_status(), out))
        }
    }
}

pub(crate) fn home_list_json(app_id: &str) -> (&'static str, String) {
    let mut out = String::with_capacity(320);
    match with_store(|store, backend| store.list_active_home_files(backend, app_id)) {
        Ok((home_id, entries)) => {
            out.push_str("{\"ok\":true,\"app_id\":\"");
            push_json_escaped(&mut out, app_id);
            out.push_str("\",\"home_id\":\"");
            push_json_escaped(&mut out, home_id.as_str());
            out.push_str("\",\"entries\":[");
            for (i, entry) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":\"");
                push_json_escaped(&mut out, &entry.name);
                out.push_str("\",\"is_dir\":");
                out.push_str(if entry.is_dir { "true" } else { "false" });
                out.push_str(",\"bytes\":");
                push_u64(&mut out, u64::from(entry.bytes));
                out.push('}');
            }
            out.push_str("]}");
            ("200 OK", out)
        }
        Err(err) => {
            err.write_json_into(&mut out);
            (err.http_status(), out)
        }
    }
}
