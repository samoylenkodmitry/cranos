use alloc::string::String;

use cranos_net::http::write_json_error_into;

use super::super::listener::ApiConnState;
use super::super::stack::{NET_STATE, is_ready};
use super::action_types::PendingHttpAction;

pub fn take_pending_http_action() -> Option<PendingHttpAction> {
    if !is_ready() {
        return None;
    }
    NET_STATE.lock().as_mut().and_then(|st| {
        if st.pending_http_actions.is_empty() {
            None
        } else {
            Some(st.pending_http_actions.remove(0))
        }
    })
}

pub fn http_conn_token(conn_idx: usize) -> Option<u64> {
    if !is_ready() {
        return None;
    }
    let guard = NET_STATE.lock();
    let conn = guard.as_ref()?.api_conns.get(conn_idx)?;
    (conn.state == ApiConnState::WaitingLlm).then_some(conn.generation)
}

pub fn http_conn_waiting(conn_idx: usize, token: u64) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    guard
        .as_ref()
        .and_then(|st| st.api_conns.get(conn_idx))
        .is_some_and(|c| c.state == ApiConnState::WaitingLlm && c.generation == token)
}

/// A client that waits for an answer. A later client on the same connection never gets it.
#[derive(Clone, Copy, Debug)]
pub struct HttpClient {
    pub conn_idx: usize,
    pub token: u64,
}

impl HttpClient {
    pub fn new(conn_idx: usize) -> Option<Self> {
        http_conn_token(conn_idx).map(|token| Self { conn_idx, token })
    }

    pub fn answer(self, body: &str) {
        self.answer_status("200 OK", body);
    }

    /// `status` is a line like `200 OK`. The body is JSON.
    pub fn answer_status(self, status: &str, body: &str) {
        finish_http_response_for(
            self.conn_idx,
            self.token,
            status,
            "application/json",
            body.as_bytes(),
        );
    }
}

pub fn finish_http_response_for(
    conn_idx: usize,
    token: u64,
    status: &str,
    content_type: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len()
        || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm
        || st.api_conns[conn_idx].generation != token
    {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, "", body);
}

pub fn finish_http_response(conn_idx: usize, status: &str, content_type: &str, body: &[u8]) {
    finish_http_response_extra(conn_idx, status, content_type, "", body);
}

/// Answers a request that works for this session also without the disk.
pub fn finish_http_change(conn_idx: usize, saved: &str, not_saved: String) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|net| net.api_conns.get_mut(conn_idx))
    {
        conn.without_disk = Some(not_saved);
    }
    finish_http_response(conn_idx, "200 OK", "application/json", saved.as_bytes());
}

pub fn finish_http_response_extra(
    conn_idx: usize,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body: &[u8],
) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return;
    }
    st.send_api_http_bytes_extra(conn_idx, status, content_type, extra_hdrs, body);
}

/// A connection owns its receipt so a recycled TCP slot never receives
/// an earlier client's response. The builder can outlive a disconnect.
pub fn await_build(idx: usize, receipt: crate::tools::BuildReceipt) {
    if let Some(conn) = NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.api_conns.get_mut(idx))
        && conn.state == ApiConnState::WaitingLlm
    {
        conn.build = Some(receipt);
    }
}

pub fn take_completed_build() -> Option<(
    usize,
    crate::tools::PendingInvocation,
    crate::tools::ToolOutcome,
)> {
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    for (idx, conn) in st.api_conns.iter_mut().enumerate() {
        if conn.state == ApiConnState::WaitingLlm
            && conn
                .build
                .as_ref()
                .is_some_and(crate::tools::is_build_complete)
        {
            let receipt = conn.build.take()?;
            if let Some((inv, outcome)) = crate::tools::take_completed_build(receipt) {
                return Some((idx, inv, outcome));
            }
        }
    }
    None
}

pub fn take_pending_api_prompt() -> Option<(usize, crate::openai::OpenAiChatRequest)> {
    if !is_ready() {
        return None;
    }
    NET_STATE
        .lock()
        .as_mut()
        .and_then(|st| st.pending_api_prompt.take())
}

pub fn cancel_pending_api_prompt(reason: &str) -> bool {
    let Some((conn_idx, _)) = take_pending_api_prompt() else {
        return false;
    };
    let mut body = String::with_capacity(reason.len() + 18);
    write_json_error_into(&mut body, reason);
    finish_http_response(
        conn_idx,
        "503 Service Unavailable",
        "application/json",
        body.as_bytes(),
    );
    true
}
