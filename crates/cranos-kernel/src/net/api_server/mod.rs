//! Inbound HTTP/1.1 API server, SSE streaming, deferred action queue, and CranVR TCP/UDP bridge.

mod action_types;
mod connection;
mod deferred;
mod responses;
mod sse;
mod vr_bridge;

pub use action_types::{PendingHttpAction, RemoteEnd};
pub use connection::enable_listeners;
pub use deferred::{
    HttpClient, await_build, cancel_pending_api_prompt, finish_http_change, finish_http_response,
    finish_http_response_extra, finish_http_response_for, http_conn_token, http_conn_waiting,
    take_completed_build, take_pending_api_prompt, take_pending_http_action,
};
pub use sse::{
    begin_api_sse, finish_api_json, finish_api_sse, is_api_conn_alive, push_api_sse_chunk,
};
pub use vr_bridge::{drain_vr_events, vr_tcp_close, vr_tcp_send, vr_udp_counts, vr_udp_send_batch};
