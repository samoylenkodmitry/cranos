use alloc::string::String;

use cranos_net::http::{
    append_http_response, check_bearer_auth as wire_check_bearer_auth, write_debug_ok_error_into,
    write_json_error_into, write_json_ok_error_into, write_json_ok_error_squote_into,
    write_serde_error_json_into,
};

use super::super::listener::{ApiConn, ApiConnState};
use super::super::stack::NetStack;
use super::action_types::{PendingHttpAction, RemoteEnd};

impl NetStack {
    pub(in crate::net) fn take_api_json_scratch(&mut self) -> String {
        let mut s = core::mem::take(&mut self.api_json_scratch);
        s.clear();
        s
    }

    pub(in crate::net) fn return_api_json_scratch(&mut self, mut scratch: String) {
        if scratch.capacity() <= 65_536 {
            scratch.clear();
            self.api_json_scratch = scratch;
        }
    }

    pub(in crate::net) fn finish_api_scratch(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        scratch: String,
    ) {
        self.send_api_http_response(conn_idx, status, content_type, &scratch);
        if scratch.capacity() <= 65_536 {
            self.api_body_scratch = scratch;
        }
    }

    pub(in crate::net) fn send_api_json_ok_err(
        &mut self,
        conn_idx: usize,
        status: &str,
        err: &str,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn send_api_json_ok_err_squote(
        &mut self,
        conn_idx: usize,
        status: &str,
        err: &str,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_ok_error_squote_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn send_api_json_err(&mut self, conn_idx: usize, status: &str, err: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_json_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn send_api_serde_err(
        &mut self,
        conn_idx: usize,
        status: &str,
        ok_false: bool,
        err: &str,
        trailing_newline: bool,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_serde_error_json_into(&mut scratch, ok_false, err, trailing_newline);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn send_api_debug_ok_err(
        &mut self,
        conn_idx: usize,
        status: &str,
        err: &str,
    ) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        write_debug_ok_error_into(&mut scratch, err);
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn send_api_json_line(&mut self, conn_idx: usize, status: &str, json: &str) {
        let mut scratch = core::mem::take(&mut self.api_body_scratch);
        scratch.clear();
        scratch.reserve(json.len() + 1);
        scratch.push_str(json);
        scratch.push('\n');
        self.finish_api_scratch(conn_idx, status, "application/json", scratch);
    }

    pub(in crate::net) fn end_session(&mut self, conn_idx: usize, request: RemoteEnd) {
        self.api_conns[conn_idx].keep_alive = false;
        self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
        self.pending_http_actions
            .push(PendingHttpAction::EndSession { conn_idx, request });
    }

    pub(in crate::net) fn send_api_http_response(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &str,
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body.as_bytes());
    }

    pub(in crate::net) fn send_api_http_bytes(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        body: &[u8],
    ) {
        self.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
    }

    pub(in crate::net) fn http_response_keep_alive(conn: &ApiConn, status: &str) -> bool {
        conn.keep_alive
            && !conn.peer_fin_recvd
            && !status.starts_with("400")
            && !status.starts_with("401")
    }

    pub(in crate::net) fn send_api_http_bytes_extra(
        &mut self,
        conn_idx: usize,
        status: &str,
        content_type: &str,
        extra_hdrs: &str,
        body: &[u8],
    ) {
        let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], status);
        let c = &mut self.api_conns[conn_idx];
        c.state = ApiConnState::Established;
        append_http_response(
            &mut c.tx_buf,
            status,
            content_type,
            extra_hdrs,
            body,
            keep_alive,
        );
        c.close_after_tx = !keep_alive;
        if !keep_alive {
            c.rx_buf.clear();
        }
        let newest = crate::fat32::number();
        c.waits_for_change = (newest > c.changes_before).then_some(newest);
        self.api_requests_served += 1;
        self.pump_tx(conn_idx);
    }

    pub(in crate::net) fn check_bearer_auth(&self, req_headers: &str, path: &str) -> bool {
        wire_check_bearer_auth(req_headers, path, &self.auth_token)
    }
}
