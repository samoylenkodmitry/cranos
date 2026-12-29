use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    API_CONN_RETAIN_CAP, clear_with_bounded_retention,
    http_request_wants_keep_alive as parse_http_keep_alive, parse_complete_http_request_len,
};

use super::super::{API_PORT, TCP_MSS};
use super::types::{ApiConnState, ConnKind, Recovery, TcpTuple};

pub(in super::super) struct ApiConn {
    pub(in super::super) generation: u64,
    pub(in super::super) build: Option<crate::tools::BuildReceipt>,
    pub(in super::super) kind: ConnKind,
    pub(in super::super) state: ApiConnState,
    pub(in super::super) tuple: TcpTuple,
    pub(in super::super) our_una: u32,
    pub(in super::super) tx_acked: usize,
    pub(in super::super) tx_sent: usize,
    pub(in super::super) recovery: Recovery,
    pub(in super::super) peer_seq: u32,
    pub(in super::super) peer_wnd: u32,
    pub(super) peer_wscale: Option<u8>,
    pub(in super::super) peer_mss: usize,
    pub(in super::super) rx_buf: Vec<u8>,
    pub(in super::super) tx_buf: Vec<u8>,
    pub(in super::super) keep_alive: bool,
    pub(in super::super) peer_fin_recvd: bool,
    pub(in super::super) close_after_tx: bool,
    pub(in super::super) changes_before: u64,
    pub(in super::super) waits_for_change: Option<u64>,
    pub(in super::super) without_disk: Option<String>,
    pub(in super::super) last_ns: u64,
    pub(in super::super) last_tx_ns: u64,
    pub(in super::super) vnc: Option<crate::kvm::VncSession>,
    pub(in super::super) vr_conn_id: u32,
}

impl ApiConn {
    pub(in super::super) fn new() -> Self {
        Self {
            generation: 1,
            build: None,
            kind: ConnKind::Http,
            state: ApiConnState::Free,
            tuple: TcpTuple {
                local_port: API_PORT,
                ..TcpTuple::default()
            },
            our_una: 0x4352_0001,
            tx_acked: 0,
            tx_sent: 0,
            recovery: Recovery::Counting(0),
            peer_seq: 0,
            peer_wnd: 65535,
            peer_wscale: None,
            peer_mss: TCP_MSS,
            rx_buf: Vec::new(),
            tx_buf: Vec::new(),
            keep_alive: false,
            peer_fin_recvd: false,
            close_after_tx: false,
            changes_before: 0,
            waits_for_change: None,
            without_disk: None,
            last_ns: 0,
            last_tx_ns: 0,
            vnc: None,
            vr_conn_id: 0,
        }
    }

    pub(in super::super) fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.build = None;
        self.state = ApiConnState::Free;
        self.tuple = TcpTuple::default();
        clear_with_bounded_retention(&mut self.rx_buf, API_CONN_RETAIN_CAP);
        clear_with_bounded_retention(&mut self.tx_buf, API_CONN_RETAIN_CAP);
        self.tx_acked = 0;
        self.tx_sent = 0;
        self.recovery = Recovery::Counting(0);
        self.keep_alive = false;
        self.peer_fin_recvd = false;
        self.close_after_tx = false;
        self.waits_for_change = None;
        self.without_disk = None;
        self.vnc = None;
        self.vr_conn_id = 0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reuse_for_syn(
        &mut self,
        kind: ConnKind,
        tuple: TcpTuple,
        isn: u32,
        peer_seq: u32,
        peer_wnd: u32,
        peer_wscale: Option<u8>,
        peer_mss: usize,
        now: u64,
    ) {
        self.generation = self.generation.wrapping_add(1).max(1);
        self.build = None;
        self.kind = kind;
        self.state = ApiConnState::SynRecvd;
        self.tuple = tuple;
        self.our_una = isn.wrapping_add(1);
        self.tx_acked = 0;
        self.tx_sent = 0;
        self.recovery = Recovery::Counting(0);
        self.peer_seq = peer_seq;
        self.peer_wnd = peer_wnd.max(1460);
        self.peer_wscale = peer_wscale;
        self.peer_mss = peer_mss;
        clear_with_bounded_retention(&mut self.rx_buf, API_CONN_RETAIN_CAP);
        clear_with_bounded_retention(&mut self.tx_buf, API_CONN_RETAIN_CAP);
        self.keep_alive = false;
        self.peer_fin_recvd = false;
        self.close_after_tx = false;
        self.changes_before = 0;
        self.waits_for_change = None;
        self.without_disk = None;
        self.last_ns = now;
        self.last_tx_ns = now;
        self.vnc = (kind == ConnKind::Vnc).then(crate::kvm::VncSession::new);
        self.vr_conn_id = 0;
    }

    pub(in super::super) fn complete_http_request_len(&self) -> Option<usize> {
        parse_complete_http_request_len(&self.rx_buf)
    }

    #[inline]
    pub(in super::super) fn is_idle_keep_alive_http(&self) -> bool {
        self.kind == ConnKind::Http
            && self.state == ApiConnState::Established
            && !self.close_after_tx
            && !self.peer_fin_recvd
            && self.rx_buf.is_empty()
            && self.tx_buf.is_empty()
            && self.waits_for_change.is_none()
    }

    #[inline]
    pub(in super::super) fn eviction_priority(&self) -> Option<(u8, u64)> {
        match self.state {
            ApiConnState::SynRecvd => Some((0, self.last_ns)),
            ApiConnState::FinWait => Some((1, self.last_ns)),
            ApiConnState::Established if self.is_idle_keep_alive_http() => {
                let tier = if self.keep_alive { 3 } else { 2 };
                Some((tier, self.last_ns))
            }
            _ => None,
        }
    }

    #[inline]
    pub(in super::super) fn our_nxt(&self) -> u32 {
        self.our_una
            .wrapping_add((self.tx_sent - self.tx_acked) as u32)
    }

    #[inline]
    pub(in super::super) fn has_unsent_or_inflight(&self) -> bool {
        self.state != ApiConnState::Free && self.tx_acked < self.tx_buf.len()
    }
}

pub(in super::super) fn http_request_wants_keep_alive(headers: &str) -> bool {
    parse_http_keep_alive(headers)
}
