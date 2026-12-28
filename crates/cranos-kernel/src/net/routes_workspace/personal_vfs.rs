use super::super::routes::{parse_param_str, parse_param_u64, parse_personal_auth};
use super::super::stack::NetStack;
use alloc::string::String;
use cranos_net::http::{HttpRequestContext, query_param};

impl NetStack {
    pub(super) fn try_dispatch_personal_vfs(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        match (method, path_base) {
            ("GET", "/personal/status") => {
                let (status, body) = crate::private_volume::personal::status_json();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/personal/namespace") => {
                let name = query_param(path, "name")
                    .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                    .unwrap_or_default();
                let quota_bytes = query_param(path, "quota_bytes")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(body_part, "quota_bytes"));
                let max_files = query_param(path, "max_files")
                    .and_then(|s| s.parse::<usize>().ok())
                    .or_else(|| {
                        crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                    });
                let (status, body) = crate::private_volume::personal::open_namespace_json(
                    &name,
                    quota_bytes,
                    max_files,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/personal/quota") => {
                let ns = query_param(path, "ns")
                    .or_else(|| crate::tools::extract_json_str(body_part, "ns"));
                let quota_bytes = query_param(path, "quota_bytes")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(body_part, "quota_bytes"));
                let max_files = query_param(path, "max_files")
                    .and_then(|s| s.parse::<usize>().ok())
                    .or_else(|| {
                        crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                    });
                let volume_quota_bytes = query_param(path, "volume_quota_bytes")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(body_part, "volume_quota_bytes"));
                let (status, body) = crate::private_volume::personal::set_quota_json(
                    ns.as_deref(),
                    quota_bytes,
                    max_files,
                    volume_quota_bytes,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/personal/write") => {
                let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
                let rel_path = query_param(path, "path")
                    .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                    .unwrap_or_default();
                let content = crate::tools::extract_json_str(body_part, "content")
                    .unwrap_or_else(|| String::from(body_part));
                let (status, body) = crate::private_volume::personal::write_file_json(
                    &ns,
                    &handle_ns,
                    token,
                    generation,
                    &rel_path,
                    content.as_bytes(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/personal/read") => {
                let (ns, handle_ns, token, generation) = parse_personal_auth(path, "");
                let rel_path = query_param(path, "path").unwrap_or_default();
                match crate::private_volume::personal::read_file_bytes(
                    &ns, &handle_ns, token, generation, &rel_path,
                ) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            ("GET", "/personal/list") => {
                let (ns, handle_ns, token, generation) = parse_personal_auth(path, "");
                let (status, body) = crate::private_volume::personal::list_files_json(
                    &ns, &handle_ns, token, generation,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/personal/delete") => {
                let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
                let rel_path = query_param(path, "path")
                    .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                    .unwrap_or_default();
                let (status, body) = crate::private_volume::personal::delete_file_json(
                    &ns, &handle_ns, token, generation, &rel_path,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/personal/rename") => {
                let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
                let from_rel = query_param(path, "from")
                    .or_else(|| crate::tools::extract_json_str(body_part, "from"))
                    .unwrap_or_default();
                let to_rel = query_param(path, "to")
                    .or_else(|| crate::tools::extract_json_str(body_part, "to"))
                    .unwrap_or_default();
                let (status, body) = crate::private_volume::personal::rename_file_json(
                    &ns, &handle_ns, token, generation, &from_rel, &to_rel,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/volumes") => {
                let (status, body) = crate::vfs_ro::unified::volumes_json();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vfs/volumes/detach") => {
                let vol = parse_param_str(path, body_part, "volume");
                let (status, body) = crate::vfs_ro::unified::detach_volume_json(&vol);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/grants") => {
                let (status, body) = crate::vfs_ro::unified::list_grants_json();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vfs/grants") => {
                let mode = parse_param_str(path, body_part, "mode");
                let consumer = parse_param_str(path, body_part, "consumer");
                let vol = parse_param_str(path, body_part, "volume");
                let rel_path = parse_param_str(path, body_part, "path");
                let is_dir = crate::tools::extract_json_bool(body_part, "is_dir").unwrap_or(false);
                let volumes_csv = parse_param_str(path, body_part, "volumes");
                let rights = parse_param_str(path, body_part, "rights");
                let (status, body) = crate::vfs_ro::unified::create_grant_json(
                    &mode,
                    &consumer,
                    &vol,
                    &rel_path,
                    is_dir,
                    &volumes_csv,
                    &rights,
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vfs/grants/revoke") => {
                let grant_id = parse_param_u64(path, body_part, "grant_id");
                let (status, body) = crate::vfs_ro::unified::revoke_grant_json(grant_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vfs/handle") => {
                let grant_id = parse_param_u64(path, body_part, "grant_id");
                let consumer = parse_param_str(path, body_part, "consumer");
                let rel_path = parse_param_str(path, body_part, "path");
                let (status, body) =
                    crate::vfs_ro::unified::open_handle_json(grant_id, &consumer, &rel_path);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/handle/list") => {
                let handle_id = parse_param_u64(path, "", "handle_id");
                let consumer = parse_param_str(path, "", "consumer");
                let (status, body) = crate::vfs_ro::unified::list_handle_json(handle_id, &consumer);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/handle/read") => {
                let handle_id = parse_param_u64(path, "", "handle_id");
                let consumer = parse_param_str(path, "", "consumer");
                let offset = parse_param_u64(path, "", "offset");
                let max_bytes = parse_param_u64(path, "", "max_bytes");
                let cap = if max_bytes == 0 {
                    65_536
                } else {
                    max_bytes as usize
                };
                match crate::vfs_ro::unified::read_handle_bytes(handle_id, &consumer, offset, cap) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            ("POST", "/vfs/op/begin") => {
                let handle_id = parse_param_u64(path, body_part, "handle_id");
                let consumer = parse_param_str(path, body_part, "consumer");
                let (status, body) = crate::vfs_ro::unified::begin_op_json(handle_id, &consumer);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vfs/cancel") => {
                let op_id = parse_param_u64(path, body_part, "op_id");
                let (status, body) = crate::vfs_ro::unified::cancel_op_json(op_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/op/finish") => {
                let op_id = parse_param_u64(path, "", "op_id");
                let consumer = parse_param_str(path, "", "consumer");
                let offset = parse_param_u64(path, "", "offset");
                let max_bytes = parse_param_u64(path, "", "max_bytes");
                let cap = if max_bytes == 0 {
                    65_536
                } else {
                    max_bytes as usize
                };
                match crate::vfs_ro::unified::finish_op_bytes(op_id, &consumer, offset, cap) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            ("GET", "/vfs/mount/list") => {
                let grant_id = parse_param_u64(path, "", "grant_id");
                let consumer = parse_param_str(path, "", "consumer");
                let mount_path = parse_param_str(path, "", "path");
                let (status, body) =
                    crate::vfs_ro::unified::mount_list_json(grant_id, &consumer, &mount_path);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vfs/mount/read") => {
                let grant_id = parse_param_u64(path, "", "grant_id");
                let consumer = parse_param_str(path, "", "consumer");
                let mount_path = parse_param_str(path, "", "path");
                let offset = parse_param_u64(path, "", "offset");
                let max_bytes = parse_param_u64(path, "", "max_bytes");
                let cap = if max_bytes == 0 {
                    65_536
                } else {
                    max_bytes as usize
                };
                match crate::vfs_ro::unified::mount_read_bytes(
                    grant_id,
                    &consumer,
                    &mount_path,
                    offset,
                    cap,
                ) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            _ => return false,
        }
        true
    }
}
