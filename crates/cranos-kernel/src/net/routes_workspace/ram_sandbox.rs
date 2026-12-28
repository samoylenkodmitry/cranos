use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, write_json_escaped};
use cranos_runtime::openai_sse::push_u64_dec;

impl NetStack {
    pub(super) fn try_dispatch_ram_sandbox(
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
            ("POST", "/ram/reload") => {
                let trimmed = body_part.trim();
                let file_path = crate::tools::extract_json_str(trimmed, "path")
                    .or_else(|| query_param(path, "path"))
                    .unwrap_or_default();
                let content =
                    crate::tools::extract_json_str(trimmed, "content").unwrap_or_default();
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
            }
            ("GET", "/ram/read") => {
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
            }
            ("POST", "/ram/delete") => {
                let file_path = crate::tools::extract_json_str(body_part.trim(), "path")
                    .or_else(|| query_param(path, "path"))
                    .unwrap_or_default();
                let deleted = crate::cranscript::ram_delete(&file_path);
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                let _ = writeln!(body, "{{\"ok\":true,\"deleted\":{deleted}}}");
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("GET", "/persist/status") => {
                let body = crate::persist::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/persist/save") => match crate::persist::save_ram_state() {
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
            },
            ("POST", "/persist/load") => match crate::persist::load_ram_state() {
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
            },
            ("GET", "/sandbox/modules") => {
                let body = crate::elf_store::list_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/sandbox/install") => {
                let name = query_param_cow(path, "name").unwrap_or_default();
                let a0 = query_param_cow(path, "a0")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                let a1 = query_param_cow(path, "a1")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
                let expect_rax =
                    query_param_cow(path, "expect_rax").and_then(|v| v.parse::<u64>().ok());
                let hex =
                    crate::tools::extract_json_str(body_part.trim(), "hex").unwrap_or_default();
                let res = crate::elf_loader::decode_hex(&hex).and_then(|elf| {
                    crate::elf_store::install_verified(&name, &elf, a0, a1, expect_rax)
                });
                match res {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("POST", "/sandbox/run") => {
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
            }
            ("POST", "/sandbox/remove") => {
                let name = query_param_cow(path, "name").unwrap_or_default();
                match crate::elf_store::remove_module(&name) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "404 Not Found", &err),
                }
            }
            ("POST", "/elf/exec") => {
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
            }
            ("POST", "/compose/leaf/register") => {
                let (ok, body) = crate::compose_rt::leaf_register_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/compose/leaf/eval") => {
                let (ok, body) = crate::compose_rt::leaf_eval_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/compose/leaf/promote") => {
                let (ok, body) = crate::compose_rt::leaf_promote_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/compose/leaf/rollback") => {
                let (ok, body) = crate::compose_rt::leaf_rollback_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/compose/leaf/status") => {
                let app = query_param_cow(path, "app").unwrap_or_default();
                let func = query_param_cow(path, "func").unwrap_or_default();
                let (ok, body) = crate::compose_rt::leaf_status_json(&app, &func);
                let status = if ok { "200 OK" } else { "404 Not Found" };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/compose/shader/render") => {
                let (ok, body) = crate::compose_rt::render_app_shader_json(body_part);
                let status = if ok {
                    "200 OK"
                } else {
                    "422 Unprocessable Entity"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            _ => return false,
        }
        true
    }
}
