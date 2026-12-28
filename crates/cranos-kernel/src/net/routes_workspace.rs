//! Compositor, display, container zygote, clipboard, web/ZIM search, and storage service endpoints.

use super::api_server::{PendingHttpAction, RemoteEnd};
use super::listener::ApiConnState;
use super::routes::{parse_param_str, parse_param_u64, parse_personal_auth};
use super::stack::NetStack;
use crate::cpu;
use crate::nvme;
use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, write_json_escaped};
use cranos_net::wire::{format_ipv4_buf, format_mac_buf};
use cranos_runtime::kernel_net_process_hotpath::parse_boot_hex_u16;
use cranos_runtime::openai_sse::{push_json_escape_strict, push_u64_dec};
use cranos_runtime::session_end::Goal;

impl NetStack {
    pub(super) fn try_dispatch_workspace(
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

        if method == "POST" && path_base == "/vm/probe64" {
            match crate::svm::run_long_mode_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "GET" && path_base == "/gpu/vsync" {
            let body = crate::nvgpu_ui::vsync_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET"
            && (path_base == "/gpu/compositor" || path_base == "/gpu/compositor/status")
        {
            let body = crate::gpu_compositor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/compositor" {
            if let Some(b) = query_param(path, "backend") {
                if b.eq_ignore_ascii_case("cpu_reference") || b.eq_ignore_ascii_case("cpu") {
                    crate::gpu_compositor::set_preferred_backend(
                        cranos_runtime::compositor::CompositorBackendKind::CpuReference,
                    );
                } else if b.eq_ignore_ascii_case("gpu_textured_quad")
                    || b.eq_ignore_ascii_case("gpu")
                {
                    crate::gpu_compositor::set_preferred_backend(
                        cranos_runtime::compositor::CompositorBackendKind::GpuTexturedQuad,
                    );
                }
            }
            if query_param(path, "inject_alloc_fail")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            {
                crate::gpu_compositor::inject_next_alloc_failure();
            }
            let body = crate::gpu_compositor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/backdrop_isolation_probe" {
            match crate::gpu_compositor::run_backdrop_isolation_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                }
            }
        } else if method == "POST" && path_base == "/gpu/quad_composite_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_quad_composite_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "GET" && path_base == "/gpu/vram_arbiter" {
            let body = crate::vram_arbiter::status_json(self.inference);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/display/topology" {
            let body = crate::display_topology::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/display/topology" {
            match crate::display_topology::apply_http_update(path, body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/demo/open" {
            let tab = query_param(path, "tab")
                .or_else(|| crate::tools::extract_json_str(body_part.trim(), "tab"));
            let gpu = query_param(path, "gpu")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::DemoMode {
                conn_idx,
                open: true,
                tab,
                gpu,
            });
        } else if method == "POST" && path_base == "/demo/close" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::DemoMode {
                conn_idx,
                open: false,
                tab: None,
                gpu: false,
            });
        } else if method == "POST" && path_base == "/gpu/vram_arbiter" {
            if let Some(mib) = query_param(path, "ui_pool_mib")
                .and_then(|v| v.parse::<u32>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "ui_pool_mib").map(|v| v as u32)
                })
            {
                let _ = crate::vram_arbiter::set_opt_in_ui_pool_mib(mib);
            }
            if let Some(us) = query_param(path, "chunk_deadline_us")
                .and_then(|v| v.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "chunk_deadline_us"))
            {
                let _ = crate::vram_arbiter::set_chunk_deadline_us(us);
            }
            let body = crate::vram_arbiter::status_json(self.inference);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/vram_arbiter/selftest" {
            let body = crate::vram_arbiter::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/glass_blur" {
            let q_u32 = |k: &str, def: u32| {
                query_param(path, k)
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(def)
            };
            let x = q_u32("x", 160);
            let y = q_u32("y", 120);
            let w = q_u32("w", 800);
            let h = q_u32("h", 500);
            let radius = q_u32("radius", 8);
            let alpha = q_u32("alpha", 72).min(255) as u8;
            let tint_rgb = query_param(path, "tint")
                .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .unwrap_or(0x1E293B);
            let sync = q_u32("sync", 0) != 0;
            match crate::nvgpu_ui::apply_glass_blur_rect(x, y, w, h, radius, tint_rgb, alpha, sync)
            {
                Ok(us) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"rect\":[{x},{y},{w},{h}],\"radius\":{radius},\"us\":{us},\"llm_vram_mib\":0}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "POST" && path_base == "/ram/reload" {
            let trimmed = body_part.trim();
            let file_path = crate::tools::extract_json_str(trimmed, "path")
                .or_else(|| query_param(path, "path"))
                .unwrap_or_default();
            let content = crate::tools::extract_json_str(trimmed, "content").unwrap_or_default();
            match crate::cranscript::ram_hot_reload(&file_path, &content) {
                Ok(bytes) => {
                    crate::work_state::mark_volatile_ram();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(file_path.len() + 48);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &file_path);
                    body.push_str("\",\"bytes\":");
                    push_u64_dec(&mut body, bytes as u64);
                    body.push_str("}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(err.len() + 48);
                    body.push_str("{\"ok\":false,\"kept_prior\":true,\"error\":\"");
                    let _ = write_json_escaped(&mut body, &err);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        body,
                    );
                }
            }
        } else if method == "GET" && path_base == "/ram/read" {
            let file_path = query_param(path, "path").unwrap_or_default();
            match crate::cranscript::ram_read(&file_path) {
                Some(content) => {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "text/plain; charset=utf-8",
                        &content,
                    );
                }
                None => {
                    self.send_api_http_response(
                        conn_idx,
                        "404 Not Found",
                        "application/json",
                        "{\"ok\":false,\"error\":\"not found\"}\n",
                    );
                }
            }
        } else if method == "POST" && path_base == "/ram/delete" {
            let file_path = crate::tools::extract_json_str(body_part.trim(), "path")
                .or_else(|| query_param(path, "path"))
                .unwrap_or_default();
            let deleted = crate::cranscript::ram_delete(&file_path);
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"deleted\":{deleted}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/persist/status" {
            let body = crate::persist::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/persist/save" {
            match crate::persist::save_ram_state() {
                Ok(sum) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(sum.path.len() + sum.note.len() + 80);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &sum.path);
                    let _ = write!(
                        body,
                        "\",\"files\":{},\"tools\":{},\"bytes\":{},\"note\":\"",
                        sum.files, sum.tools, sum.bytes
                    );
                    let _ = write_json_escaped(&mut body, &sum.note);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
        } else if method == "GET" && path_base == "/personal/status" {
            let (status, body) = crate::private_volume::personal::status_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/namespace" {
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
            let (status, body) =
                crate::private_volume::personal::open_namespace_json(&name, quota_bytes, max_files);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/quota" {
            let ns =
                query_param(path, "ns").or_else(|| crate::tools::extract_json_str(body_part, "ns"));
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
        } else if method == "POST" && path_base == "/personal/write" {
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
        } else if method == "GET" && path_base == "/personal/read" {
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
        } else if method == "GET" && path_base == "/personal/list" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, "");
            let (status, body) = crate::private_volume::personal::list_files_json(
                &ns, &handle_ns, token, generation,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/delete" {
            let (ns, handle_ns, token, generation) = parse_personal_auth(path, body_part);
            let rel_path = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_default();
            let (status, body) = crate::private_volume::personal::delete_file_json(
                &ns, &handle_ns, token, generation, &rel_path,
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/personal/rename" {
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
        } else if method == "GET" && path_base == "/vfs/volumes" {
            let (status, body) = crate::vfs_ro::unified::volumes_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/volumes/detach" {
            let vol = parse_param_str(path, body_part, "volume");
            let (status, body) = crate::vfs_ro::unified::detach_volume_json(&vol);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/grants" {
            let (status, body) = crate::vfs_ro::unified::list_grants_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/grants" {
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
        } else if method == "POST" && path_base == "/vfs/grants/revoke" {
            let grant_id = parse_param_u64(path, body_part, "grant_id");
            let (status, body) = crate::vfs_ro::unified::revoke_grant_json(grant_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/handle" {
            let grant_id = parse_param_u64(path, body_part, "grant_id");
            let consumer = parse_param_str(path, body_part, "consumer");
            let rel_path = parse_param_str(path, body_part, "path");
            let (status, body) =
                crate::vfs_ro::unified::open_handle_json(grant_id, &consumer, &rel_path);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/handle/list" {
            let handle_id = parse_param_u64(path, "", "handle_id");
            let consumer = parse_param_str(path, "", "consumer");
            let (status, body) = crate::vfs_ro::unified::list_handle_json(handle_id, &consumer);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/handle/read" {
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
        } else if method == "POST" && path_base == "/vfs/op/begin" {
            let handle_id = parse_param_u64(path, body_part, "handle_id");
            let consumer = parse_param_str(path, body_part, "consumer");
            let (status, body) = crate::vfs_ro::unified::begin_op_json(handle_id, &consumer);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vfs/cancel" {
            let op_id = parse_param_u64(path, body_part, "op_id");
            let (status, body) = crate::vfs_ro::unified::cancel_op_json(op_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/op/finish" {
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
        } else if method == "GET" && path_base == "/vfs/mount/list" {
            let grant_id = parse_param_u64(path, "", "grant_id");
            let consumer = parse_param_str(path, "", "consumer");
            let mount_path = parse_param_str(path, "", "path");
            let (status, body) =
                crate::vfs_ro::unified::mount_list_json(grant_id, &consumer, &mount_path);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vfs/mount/read" {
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
        } else if method == "GET" && path_base == "/sandbox/modules" {
            let body = crate::elf_store::list_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/sandbox/install" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let expect_rax =
                query_param_cow(path, "expect_rax").and_then(|v| v.parse::<u64>().ok());
            let hex = crate::tools::extract_json_str(body_part.trim(), "hex").unwrap_or_default();
            let res = crate::elf_loader::decode_hex(&hex).and_then(|elf| {
                crate::elf_store::install_verified(&name, &elf, a0, a1, expect_rax)
            });
            match res {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/sandbox/run" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            match crate::elf_store::run_module(&name, a0, a1) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "POST" && path_base == "/sandbox/remove" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            match crate::elf_store::remove_module(&name) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "POST" && path_base == "/elf/exec" {
            let trimmed = body_part.trim();
            let hex = crate::tools::extract_json_str(trimmed, "hex").unwrap_or_default();
            let a0 = query_param_cow(path, "a0")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            let a1 = query_param_cow(path, "a1")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
            match crate::elf_loader::decode_hex(&hex) {
                Ok(elf) => match crate::elf_loader::exec_elf64(&elf, a0, a1, 0, 0, 250) {
                    Ok(run) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"rax\":{},\"entry_va\":\"{:#x}\",\"code_bytes\":{},\"elapsed_ns\":{}}}",
                            run.rax, run.code_va, run.code_bytes, run.elapsed_ns
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        let mut msg = String::with_capacity(32);
                        let _ = write!(msg, "{err:?}");
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &msg);
                    }
                },
                Err(err) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "POST" && path_base == "/compose/leaf/register" {
            let (ok, body) = crate::compose_rt::leaf_register_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/eval" {
            let (ok, body) = crate::compose_rt::leaf_eval_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/promote" {
            let (ok, body) = crate::compose_rt::leaf_promote_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/leaf/rollback" {
            let (ok, body) = crate::compose_rt::leaf_rollback_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/compose/leaf/status" {
            let app = query_param_cow(path, "app").unwrap_or_default();
            let func = query_param_cow(path, "func").unwrap_or_default();
            let (ok, body) = crate::compose_rt::leaf_status_json(&app, &func);
            let status = if ok { "200 OK" } else { "404 Not Found" };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/compose/shader/render" {
            let (ok, body) = crate::compose_rt::render_app_shader_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/persist/load" {
            match crate::persist::load_ram_state() {
                Ok(sum) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(sum.path.len() + 64);
                    body.push_str("{\"ok\":true,\"path\":\"");
                    let _ = write_json_escaped(&mut body, &sum.path);
                    let _ = writeln!(
                        body,
                        "\",\"files\":{},\"tools\":{},\"bytes\":{}}}",
                        sum.files, sum.tools, sum.bytes
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
            }
        } else if method == "GET" && path_base == "/gpu/probe" {
            let body = crate::nvgpu::probe_report();
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
        } else if method == "POST" && path_base == "/gpu/pause" {
            match crate::nvgpu_exec::pause_compute() {
                Ok(()) => {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "{\"ok\":true,\"paused\":true}\n",
                    );
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/resume" {
            crate::nvgpu_exec::resume_compute();
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "application/json",
                "{\"ok\":true,\"paused\":false}\n",
            );
        } else if method == "POST" && path_base == "/gpu/init" {
            if crate::gpu_bridge::is_card_service_ready() {
                crate::nvgpu_card::clear_shared_card_unsupported();
                if crate::nvgpu_exec::try_attach_shared_compute() {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "{\"ok\":true,\"mode\":\"shared\",\"status\":\"shared compute ready\"}\n",
                    );
                } else {
                    self.send_api_http_response(
                        conn_idx,
                        "500 Internal Server Error",
                        "application/json",
                        "{\"ok\":false,\"mode\":\"shared\",\"error\":\"shared compute attach failed\"}\n",
                    );
                }
            } else {
                match crate::nvgpu::init_gsp() {
                    Ok(msg) => {
                        #[cfg(feature = "wgpu-custom")]
                        crate::wgpu_custom::reset_gr_fault();
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(msg.len() + 28);
                        body.push_str("{\"ok\":true,\"status\":\"");
                        let _ = write_json_escaped(&mut body, &msg);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(msg) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg)
                    }
                }
            }
        } else if method == "POST" && path_base == "/gpu/bench" {
            match crate::nvgpu_exec::run_bench() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"bench\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/ui_bench" {
            match crate::nvgpu_ui::run_ui_bench() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/gpu/unload" {
            match crate::nvgpu::unload_gsp() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"status\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "GET" && path_base == "/power/sleep/status" {
            let body = crate::s3_sleep::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/sleep" {
            let dry_run = crate::tools::extract_json_bool(body_part, "dry_run").unwrap_or(false);
            let delay_ms = crate::tools::extract_json_u64(body_part, "delay_ms")
                .unwrap_or(200)
                .clamp(50, 5_000);
            match crate::s3_sleep::preflight_check() {
                Ok(pf) => {
                    if dry_run {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"dry_run\":true,\"entering_s3\":false,\"supported\":true,\"ready\":true,\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\",\"s3_slp_typ_a\":{},\"s3_slp_typ_b\":{}}}",
                            pf.plan.ports.control_a,
                            pf.plan.facs_phys,
                            pf.trampoline_phys,
                            pf.plan.sleep.a,
                            pf.plan.sleep.b
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    } else {
                        self.pending_sleep = Some(
                            cpu::now_nanos().saturating_add(delay_ms.saturating_mul(1_000_000)),
                        );
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"entering_s3\":true,\"delay_ms\":{delay_ms},\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\"}}",
                            pf.plan.ports.control_a, pf.plan.facs_phys, pf.trampoline_phys
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                }
                Err(rej) => {
                    let status = if rej.supported {
                        "409 Conflict"
                    } else {
                        "501 Not Implemented"
                    };
                    let blockers = crate::s3_sleep::blockers_json(&rej.active_blockers);
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(blockers.len() + rej.reason.len() + 80);
                    let _ = write!(
                        body,
                        "{{\"ok\":false,\"entering_s3\":false,\"supported\":{},\"active_blockers\":{blockers},\"error\":\"",
                        rej.supported
                    );
                    let _ = write_json_escaped(&mut body, &rej.reason);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, status, "application/json", body);
                }
            }
        } else if method == "GET" && path_base == "/power/sleep/policy" {
            let target = query_param_cow(path, "target");
            match crate::s3_device_policy::policy_json(target.as_deref()) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false),
            }
        } else if method == "POST" && path_base == "/power/sleep/policy" {
            let target = query_param_cow(path, "target");
            match crate::s3_device_policy::update_policy_json(body_part, target.as_deref()) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false),
            }
        } else if method == "POST" && path_base == "/power/sleep/selftest" {
            let (ok, body) = crate::s3_device_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/power/battery/policy" {
            let body = crate::battery_power_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/battery/selftest" {
            match crate::battery_power_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/power/idle/policy" {
            let body = crate::session_idle_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/power/idle/selftest" {
            let body = crate::session_idle_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/reboot" {
            let body = crate::session_end::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && (path_base == "/reboot" || path_base == "/poweroff") {
            let goal = if path_base == "/poweroff" {
                Goal::PowerOff
            } else {
                let entry = query_param_cow(path, "entry")
                    .or_else(|| crate::tools::extract_json_str(body_part, "entry").map(Cow::Owned));
                Goal::Restart {
                    entry: entry.as_deref().and_then(parse_boot_hex_u16),
                }
            };
            let wants = |key| crate::tools::extract_json_bool(body_part, key) == Some(true);
            if wants("force") {
                self.pending_end = Some((cpu::now_nanos() + 250_000_000, goal));
                let body = crate::session_end::remote_answer(goal, Vec::new());
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            } else if wants("cancel") {
                self.end_session(conn_idx, RemoteEnd::Cancel);
            } else {
                self.end_session(conn_idx, RemoteEnd::Begin(goal));
            }
        } else if method == "GET" && path_base == "/sys" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(2048);
            body.push_str(crate::RELEASE);
            body.push_str(" Bare-Metal Rescue, Sandbox, Network & KVM Node\n");
            let vnc_port = self.vnc_port();
            for iface in self.engine.router.interfaces() {
                let drv = self
                    .engine
                    .iface_by_id(iface.id)
                    .map_or("none", |k| k.hw.driver_name());
                let lease = iface.ipv4;
                let mut mac_buf = [0u8; 17];
                format_mac_buf(iface.mac, &mut mac_buf);
                let mac_s = core::str::from_utf8(&mac_buf).unwrap_or("00:00:00:00:00:00");
                let mut ip_b = [0u8; 15];
                let mut mask_b = [0u8; 15];
                let mut gw_b = [0u8; 15];
                let mut dns_b = [0u8; 15];
                let ip_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.ip), &mut ip_b);
                let mask_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.mask), &mut mask_b);
                let gw_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.gw), &mut gw_b);
                let dns_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.dns), &mut dns_b);
                let _ = writeln!(
                    body,
                    "NIC {}: {} [{}] ({}) link={}({}Mbps) IP={} Mask={} GW={} DNS={} VNC=:{}",
                    iface.name,
                    drv,
                    iface.kind.as_str(),
                    mac_s,
                    if iface.link_up { "UP" } else { "DOWN" },
                    iface.speed_mbps,
                    core::str::from_utf8(&ip_b[..ip_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&mask_b[..mask_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&gw_b[..gw_n]).unwrap_or("0.0.0.0"),
                    core::str::from_utf8(&dns_b[..dns_n]).unwrap_or("0.0.0.0"),
                    vnc_port
                );
            }
            let _ = writeln!(body, "ESP: {}", crate::fat32::summary_line());
            let _ = writeln!(body, "NTFS: {}", crate::ntfs::summary_line());
            let _ = writeln!(body, "Sandbox: {}", crate::sandbox::summary_line());
            let _ = writeln!(
                body,
                "GPU: {} | LLM: {}",
                crate::nvgpu::summary_line(),
                crate::nvgpu_llm::status_line()
            );
            if let Some(pl) = crate::nvgpu_qwen4::prof_line() {
                let _ = writeln!(body, "Qwen4Prof: {pl}");
            }
            let _ = write!(body, "Model: {}\n\n", self.active_model_name);
            body.push_str(&nvme::smart_and_gpt_report());
            body.push('\n');
            body.push_str(&crate::ring0::gpu_report());
            self.finish_api_scratch(conn_idx, "200 OK", "text/plain", body);
        } else if method == "GET" && path_base == "/search/web" {
            let q = query_param(path, "q").unwrap_or_default();
            if q.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing ?q=\"}\n",
                );
                return true;
            }
            let limit = query_param(path, "n")
                .or_else(|| query_param(path, "limit"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(5);
            let engine = query_param(path, "engine");
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::WebSearch {
                    conn_idx,
                    query: q,
                    limit,
                    engine,
                });
        } else if method == "GET" && path_base == "/search/fetch" {
            let url = query_param(path, "url").unwrap_or_default();
            if url.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing ?url=\"}\n",
                );
                return true;
            }
            let max_chars = query_param(path, "max")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8000);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::WebFetch {
                conn_idx,
                url,
                max_chars,
            });
        } else if (method == "GET" || method == "POST") && path_base == "/search/config" {
            if let Some(u) = query_param_cow(path, "searxng")
                .or_else(|| crate::tools::extract_json_str(body_part, "searxng").map(Cow::Owned))
            {
                crate::web::set_searxng_url(&u);
            }
            let cur = crate::web::searxng_url().unwrap_or_default();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(cur.len() + 28);
            body.push_str("{\"ok\":true,\"searxng\":\"");
            push_json_escape_strict(&mut body, &cur);
            body.push_str("\"}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/search/index" {
            let p = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                .unwrap_or_else(|| String::from("/"));
            let max_files = query_param(path, "max_files")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| {
                    crate::tools::extract_json_u64(body_part, "max_files").map(|v| v as usize)
                })
                .unwrap_or(8000);
            let max_mb = query_param(path, "max_mb")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "max_mb").map(|v| v as usize))
                .unwrap_or(128);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SearchIndex {
                    conn_idx,
                    path: p,
                    max_files,
                    max_mb,
                });
        } else if method == "GET" && path_base == "/search/files" {
            let q = query_param_cow(path, "q").unwrap_or_default();
            let mode = query_param_cow(path, "mode").unwrap_or(Cow::Borrowed("bm25"));
            let limit = query_param_cow(path, "limit")
                .or_else(|| query_param_cow(path, "n"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            match crate::search_index::query(&q, &mode, limit) {
                Ok((hits, us)) => {
                    let body = crate::search_index::format_hits_json(&q, &mode, us, &hits);
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(e) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(e.len() + 28);
                    body.push_str("{\"ok\":false,\"error\":\"");
                    push_json_escape_strict(&mut body, &e);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
            }
        } else if method == "GET" && path_base == "/search/status" {
            let body = match crate::search_index::stats() {
                Some(s) => crate::search_index::format_stats_json(&s),
                None => String::from("{\"ok\":true,\"docs\":0,\"indexed\":false}\n"),
            };
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/zim/browse" {
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "text/html; charset=utf-8",
                crate::zim::BROWSE_HTML,
            );
        } else if method == "GET" && path_base == "/zim/list" {
            let rescan = query_param(path, "rescan")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ZimList { conn_idx, rescan });
        } else if method == "GET" && path_base == "/zim/search" {
            let query = query_param(path, "q")
                .or_else(|| query_param(path, "query"))
                .unwrap_or_default();
            let archive = query_param(path, "archive").filter(|s| !s.trim().is_empty());
            let mode = query_param(path, "mode").filter(|s| !s.trim().is_empty());
            let limit = query_param(path, "limit")
                .or_else(|| query_param(path, "n"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                });
        } else if method == "GET" && path_base == "/zim/read" {
            let archive = query_param(path, "archive").unwrap_or_default();
            let art_path = query_param(path, "path").unwrap_or_default();
            let max_chars = query_param(path, "max")
                .or_else(|| query_param(path, "max_chars"))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8000);
            let offset = query_param(path, "offset")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let raw = query_param(path, "raw")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::ZimRead {
                conn_idx,
                archive,
                path: art_path,
                max_chars,
                offset,
                raw,
            });
        } else if method == "GET" && path_base == "/desktop/text/policy" {
            let body = crate::display_text_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/text/selftest" {
            let (ok, body) = crate::display_text_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if (method == "GET" || method == "POST") && path_base == "/desktop" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Desktop {
                conn_idx,
                payload: if method == "POST" {
                    String::from(body_part)
                } else {
                    String::new()
                },
            });
        } else if method == "GET" && path_base == "/desktop/controls" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::DesktopControls { conn_idx });
        } else if method == "GET" && path_base == "/desktop/work_state" {
            let status = crate::work_state::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/desktop/tray" {
            let body = crate::system_tray::tray_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/tray/invoke" {
            let (status, body) = crate::system_tray::invoke_tray_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/hotkeys" {
            let body = crate::system_tray::hotkeys_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/pacer/status" {
            let body = crate::frame_pacer::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/pacer/selftest" {
            let body = crate::frame_pacer::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/workspace/policy" {
            let body = crate::workspace_window_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/workspace/selftest" {
            let body = crate::workspace_window_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/dnd/policy" {
            let body = crate::notification_dnd_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/dnd/selftest" {
            let body = crate::notification_dnd_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/dnd-transfer/policy" {
            let body = crate::dnd_transfer_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/dnd-transfer/selftest" {
            match crate::dnd_transfer_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/desktop/color/policy" {
            let body = crate::color_management_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/color/selftest" {
            let body = crate::color_management_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/desktop/print/policy" {
            let body = crate::print_spool_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/print/selftest" {
            match crate::print_spool_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/desktop/screen-share/policy" {
            let body = crate::screen_share_portal::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/desktop/screen-share/selftest" {
            match crate::screen_share_portal::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/storage/service" {
            let status = crate::storage_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/storage/service/start" {
            match crate::tools::start_storage_service_vm() {
                Ok(()) => {
                    let svc = crate::storage_bridge::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(svc.len() + 32);
                    let _ = writeln!(body, "{{\"ok\":true,\"storage_service\":{svc}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/storage/service/stop" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::StopStorageService { conn_idx });
        } else if method == "POST" && path_base == "/storage/service/allow-writes" {
            match crate::storage_bridge::allow_writes_with_faulted_disk() {
                Ok(changed) => {
                    let svc = crate::storage_bridge::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(svc.len() + 48);
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"changed\":{changed},\"storage_service\":{svc}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "GET" && path_base == "/storage/sticks" {
            let status = crate::sticks::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/storage/volumes/health" {
            let body = crate::volume_health_status::health_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/volumes/selftest" {
            match crate::volume_health_status::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else {
            return false;
        }
        true
    }
}
