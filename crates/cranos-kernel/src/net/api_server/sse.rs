use cranos_net::http::{append_sse_chunk, append_sse_eof, append_sse_headers};

use super::super::listener::ApiConnState;
use super::super::stack::{NET_STATE, is_ready};

pub fn is_api_conn_alive(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    conn_idx < st.api_conns.len()
        && matches!(
            st.api_conns[conn_idx].state,
            ApiConnState::WaitingLlm | ApiConnState::Streaming
        )
}

pub fn begin_api_sse(conn_idx: usize) -> bool {
    if !is_ready() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::WaitingLlm {
        return false;
    }
    let c = &mut st.api_conns[conn_idx];
    c.state = ApiConnState::Streaming;
    c.keep_alive = false;
    c.tx_buf.clear();
    c.tx_acked = 0;
    c.tx_sent = 0;
    append_sse_headers(&mut c.tx_buf);
    c.close_after_tx = false;
    c.rx_buf.clear();
    st.api_requests_served += 1;
    st.pump_tx(conn_idx);
    true
}

pub fn push_api_sse_chunk(conn_idx: usize, data: &[u8]) -> bool {
    if data.is_empty() || !is_ready() {
        return is_api_conn_alive(conn_idx);
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return false;
    }
    let c = &mut st.api_conns[conn_idx];
    if c.tx_acked >= 4096 && c.tx_acked == c.tx_buf.len() {
        c.tx_buf.clear();
        c.tx_acked = 0;
        c.tx_sent = 0;
    }
    append_sse_chunk(&mut c.tx_buf, data);
    st.pump_tx(conn_idx);
    true
}

pub fn finish_api_sse(conn_idx: usize) {
    if !is_ready() {
        return;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return;
    };
    if conn_idx >= st.api_conns.len() || st.api_conns[conn_idx].state != ApiConnState::Streaming {
        return;
    }
    let c = &mut st.api_conns[conn_idx];
    append_sse_eof(&mut c.tx_buf);
    c.close_after_tx = true;
    st.pump_tx(conn_idx);
}

pub fn finish_api_json(conn_idx: usize, body: &str) {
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
    st.send_api_http_response(conn_idx, "200 OK", "application/json", body);
}
