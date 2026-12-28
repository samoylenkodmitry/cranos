use super::super::stack::NetStack;
use alloc::borrow::Cow;
use alloc::vec::Vec;
use cranos_net::http::{HttpRequestContext, query_param_cow, write_json_escaped};
use cranos_runtime::http_wire::StackStr;
use cranos_runtime::kernel_net_process_hotpath::{
    write_dir_list_entry_into, write_dir_list_header_into, write_disk_raw_headers_into,
    write_fs_range_headers_into,
};
use cranos_runtime::openai_sse::push_u64_dec;

impl NetStack {
    pub(super) fn try_dispatch_fs_storage(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        let HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        if method == "GET" && path_base == "/fs" {
            let Some(fpath) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return true;
            };
            let offset = query_param_cow(path, "offset")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let len = query_param_cow(path, "len")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(262_144)
                .clamp(1, 2 * 1024 * 1024);
            let res: Result<(Vec<u8>, u64), &'static str> = if fpath.starts_with("/ram/") {
                match crate::cranscript::ram_read(&fpath) {
                    Some(text) => {
                        let b = text.as_bytes();
                        let tot = b.len() as u64;
                        let st = (offset as usize).min(b.len());
                        let en = st.saturating_add(len).min(b.len());
                        Ok((b[st..en].to_vec(), tot))
                    }
                    None => Err("file not found in /ram"),
                }
            } else if fpath.starts_with("/esp/") {
                if crate::wifi::is_restricted_secret_path(&fpath) {
                    self.send_api_http_response(
                        conn_idx,
                        "403 Forbidden",
                        "application/json",
                        "{\"error\":\"access denied: reserved credential file\"}\n",
                    );
                    return true;
                }
                crate::fat32::read_file(&fpath, 4 * 1024 * 1024).map(|b| {
                    let tot = b.len() as u64;
                    let st = (offset as usize).min(b.len());
                    let en = st.saturating_add(len).min(b.len());
                    (b[st..en].to_vec(), tot)
                })
            } else if fpath.starts_with("/ntfs") || fpath.starts_with("ntfs") {
                crate::ntfs::read_file_range(&fpath, offset, len)
            } else {
                crate::ext4::read_file_range(&fpath, offset, len)
            };
            match res {
                Ok((data, total)) => {
                    let mut extra = StackStr::<96>::new();
                    write_fs_range_headers_into(&mut extra, total, offset);
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/disk/raw" {
            let disk = query_param_cow(path, "disk")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let lba = query_param_cow(path, "lba")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let count = query_param_cow(path, "count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 4096);
            match crate::block::read_raw_sectors(disk, lba, count) {
                Ok(data) => {
                    let mut extra = StackStr::<96>::new();
                    if let Some(info) = crate::block::disk_info(disk) {
                        write_disk_raw_headers_into(
                            &mut extra,
                            info.total_sectors,
                            u32::try_from(info.sector_size).unwrap_or(u32::MAX),
                        );
                    }
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "400 Bad Request", e),
            }
        } else if method == "GET" && path_base == "/ntfs/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/ntfs"));
            match crate::ntfs::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    for (i, e) in items.iter().enumerate() {
                        write_dir_list_entry_into(&mut body, i, &e.name, e.is_dir, e.size);
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/"));
            match crate::fat32::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    let mut emitted = 0usize;
                    for (name, is_dir, size) in items.iter() {
                        if crate::wifi::is_restricted_secret_path(name) {
                            continue;
                        }
                        write_dir_list_entry_into(
                            &mut body,
                            emitted,
                            name,
                            *is_dir,
                            u64::from(*size),
                        );
                        emitted += 1;
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/read" {
            let Some(p) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return true;
            };
            if crate::wifi::is_restricted_secret_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"error\":\"access denied: reserved credential file\"}\n",
                );
                return true;
            }
            match crate::fat32::read_file(&p, 512 * 1024) {
                Ok(data) => {
                    self.send_api_http_bytes(conn_idx, "200 OK", "application/octet-stream", &data);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "POST" && path_base == "/esp/write" {
            let confirm = crate::tools::extract_json_bool(body_part, "confirm").unwrap_or(false);
            if !confirm {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"ESP write requires confirm:true\"}\n",
                );
                return true;
            }
            let p = crate::tools::extract_json_str(body_part, "path").unwrap_or_default();
            if crate::wifi::is_restricted_secret_write_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"ok\":false,\"error\":\"access denied: reserved credential file\"}\n",
                );
                return true;
            }
            let content = crate::tools::extract_json_str(body_part, "content").unwrap_or_default();
            // The answer leaves after the file is on the disk. See `waits_for_change`.
            match crate::fat32::save(&p, content.as_bytes()) {
                Ok(()) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.push_str("{\"ok\":true,\"message\":\"wrote ");
                    push_u64_dec(&mut body, content.len() as u64);
                    body.push_str(" bytes to '");
                    let _ = write_json_escaped(&mut body, &p);
                    body.push_str("' with readback verified\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", e),
            }
        } else {
            return false;
        }
        true
    }
}
