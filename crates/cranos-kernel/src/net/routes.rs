//! HTTP/1.1 API request parsing, authentication/lock-screen gating, and top-level dispatch.

use alloc::string::String;
use cranos_net::http::{HttpRequestContext, parse_http_request_line, query_param};

use super::listener;
use super::stack::NetStack;

pub(super) fn parse_param_u64(path: &str, body_part: &str, key: &str) -> u64 {
    query_param(path, key)
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            crate::tools::extract_json_str(body_part, key).and_then(|s| s.parse::<u64>().ok())
        })
        .or_else(|| crate::tools::extract_json_u64(body_part, key))
        .unwrap_or(0)
}

pub(super) fn parse_param_str(path: &str, body_part: &str, key: &str) -> String {
    query_param(path, key)
        .or_else(|| crate::tools::extract_json_str(body_part, key))
        .unwrap_or_default()
}

pub(super) fn parse_personal_auth(path: &str, body_part: &str) -> (String, String, u64, u64) {
    let ns = query_param(path, "ns")
        .or_else(|| crate::tools::extract_json_str(body_part, "ns"))
        .unwrap_or_default();
    let handle_ns = query_param(path, "handle_ns")
        .or_else(|| crate::tools::extract_json_str(body_part, "handle_ns"))
        .unwrap_or_else(|| ns.clone());
    let token = query_param(path, "token")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| {
            crate::tools::extract_json_str(body_part, "token").and_then(|s| s.parse::<u64>().ok())
        })
        .or_else(|| crate::tools::extract_json_u64(body_part, "token"))
        .unwrap_or(0);
    let generation = query_param(path, "generation")
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| crate::tools::extract_json_u64(body_part, "generation"))
        .unwrap_or(1);
    (ns, handle_ns, token, generation)
}

impl NetStack {
    pub(super) fn handle_api_http_request(&mut self, conn_idx: usize) {
        let Some(req_len) = self.api_conns[conn_idx].complete_http_request_len() else {
            return;
        };
        let mut req_buf = core::mem::take(&mut self.api_req_scratch);
        req_buf.clear();
        let valid_utf8 = match core::str::from_utf8(&self.api_conns[conn_idx].rx_buf[..req_len]) {
            Ok(s) => {
                req_buf.push_str(s);
                self.api_conns[conn_idx].rx_buf.drain(..req_len);
                true
            }
            Err(_) => false,
        };
        if !valid_utf8 {
            if req_buf.capacity() <= 65_536 {
                self.api_req_scratch = req_buf;
            }
            self.api_conns[conn_idx].keep_alive = false;
            self.api_conns[conn_idx].rx_buf.clear();
            self.send_api_http_response(conn_idx, "400 Bad Request", "text/plain", "invalid utf8");
            return;
        }
        self.dispatch_api_http_request(conn_idx, &req_buf);
        if req_buf.capacity() <= 65_536 {
            self.api_req_scratch = req_buf;
        }
    }

    fn dispatch_api_http_request(&mut self, conn_idx: usize, req: &str) {
        let (hdr_part, body_part) = req.split_once("\r\n\r\n").unwrap_or((req, ""));
        self.api_conns[conn_idx].keep_alive = !self.api_conns[conn_idx].peer_fin_recvd
            && listener::http_request_wants_keep_alive(hdr_part);
        let (method, path, path_base) =
            match crate::ring3_core_services::parse_http_request_ring3(hdr_part) {
                Ok(Some(b)) => (
                    &hdr_part[..b.method_len],
                    &hdr_part[b.path_off..b.path_off + b.path_len],
                    &hdr_part[b.path_off..b.path_off + b.path_base_len],
                ),
                Ok(None) => parse_http_request_line(hdr_part),
                Err(
                    crate::ring3_core_services::Ring3HttpParseErr::MalformedRequest
                    | crate::ring3_core_services::Ring3HttpParseErr::TraversalRejected,
                ) => {
                    self.api_conns[conn_idx].keep_alive = false;
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"rejected by Ring-3 HTTP parser\"}\n",
                    );
                    return;
                }
                Err(crate::ring3_core_services::Ring3HttpParseErr::ServiceFaulted) => {
                    self.api_conns[conn_idx].keep_alive = false;
                    self.send_api_http_response(
                        conn_idx,
                        "503 Service Unavailable",
                        "application/json",
                        "{\"ok\":false,\"error\":\"Ring-3 HTTP service faulted and restarted\"}\n",
                    );
                    return;
                }
            };
        // A question changes nothing. Its answer waits for no disk.
        let is_question = matches!(method, "GET" | "HEAD" | "OPTIONS");
        self.api_conns[conn_idx].changes_before = if is_question {
            u64::MAX
        } else {
            crate::fat32::number()
        };

        if method == "OPTIONS" {
            self.send_api_http_response(conn_idx, "204 No Content", "text/plain", "");
            return;
        }
        if path_base != "/health" && !self.check_bearer_auth(hdr_part, path) {
            self.send_api_http_bytes_extra(
                conn_idx,
                "401 Unauthorized",
                "application/json",
                "WWW-Authenticate: Bearer realm=\"CranOS\"\r\n",
                b"{\"error\":\"unauthorized (supply Authorization: Bearer <token> or ?token=...)\"}\n",
            );
            return;
        }
        if !is_question {
            crate::prepare::note_request();
        }
        // The check above passes every caller when the computer has no token.
        if crate::lock_screen::is_locked()
            && !cranos_runtime::lock::remote_allowed(method, path_base, !self.auth_token.is_empty())
        {
            self.send_api_http_response(
                conn_idx,
                "423 Locked",
                "application/json",
                "{\"error\":\"The desktop is locked. Only a caller with the token of this computer has access.\"}\n",
            );
            return;
        }

        let ctx = HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part,
            body_part,
        };
        if self.try_dispatch_system(conn_idx, ctx)
            || self.try_dispatch_platform(conn_idx, ctx)
            || self.try_dispatch_workspace(conn_idx, ctx)
            || self.try_dispatch_services(conn_idx, ctx)
        {
            return;
        }

        self.send_api_http_response(
            conn_idx,
            "404 Not Found",
            "application/json",
            "{\"endpoints\":[\"/health\",\"/kvm\",\"/screen.bmp\",\"/logs\",\"/sys\",\"/triage\",\"/bundle.json\",\"/tools\",\"POST /tool\",\"POST /script\",\"POST /sandbox\",\"/gpu/hal\",\"/gpu/hal/status\",\"/gpu/probe\",\"POST /gpu/init\",\"POST /gpu/config\",\"POST /gpu/bench\",\"POST /gpu/ui_bench\",\"POST /gpu/unload\",\"/power/sleep/status\",\"POST /power/sleep\",\"/vm/status\",\"/vm/virt/status\",\"/adb/status\",\"POST /adb/connect\",\"POST /adb/shell\",\"POST /adb/push\",\"POST /adb/cmd\",\"POST /adb/key\",\"/wifi/status\",\"POST /wifi/scan\",\"POST /wifi/connect\",\"POST /wifi/disconnect\",\"POST /wifi/forget\",\"/capture.pcap\",\"/boot/entries\",\"/boot/trace\",\"/boot/budget\",\"POST /boot/budget/compare\",\"/boot/warm-handoff/status\",\"POST /boot/warm-reboot\",\"/models\",\"POST /models/load\",\"POST /models/unload\",\"/fs\",\"/disk/raw\",\"/ntfs/list\",\"/esp/list\",\"/esp/read\",\"POST /esp/write\",\"/bench.bin\",\"POST /input\",\"/reboot\",\"POST /reboot\",\"POST /poweroff\",\"/search/web\",\"/search/fetch\",\"/search/config\",\"POST /search/config\",\"/search/index\",\"/search/files\",\"/search/status\",\"/zim/list\",\"/zim/search\",\"/zim/read\",\"/zim/browse\",\"/desktop\",\"POST /desktop\",\"/v1/models\",\"POST /v1/chat/completions\"]}\n",
        );
    }
}
