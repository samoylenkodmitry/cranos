//! Receive path shared by the HTTP and VNC listeners. The host tests replace
//! the NIC and dispatch callbacks while running this state machine unchanged.

mod conn;
mod rx;
mod syn;
mod types;

pub(super) use conn::{ApiConn, http_request_wants_keep_alive};
pub(super) use types::{ApiConnState, ConnKind, ReceiveStats, Recovery, TcpTuple};
