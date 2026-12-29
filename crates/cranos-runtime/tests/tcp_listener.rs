extern crate alloc;
use std::sync::atomic::AtomicU64;

#[allow(dead_code)]
#[path = "../../cranos-kernel/src/net/listener/mod.rs"]
mod listener;
#[path = "../../cranos-kernel/src/net/transmit.rs"]
mod transmit;
use cranos_runtime::net_iface::IfaceId;
use listener::{ApiConn, ApiConnState, TcpTuple};

static LAST_REMOTE_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
const API_PORT: u16 = 8080;
const VNC_PORT: u16 = 5900;
const CRANVR_PORT: u16 = 9950;
const TCP_MSS: usize = 1460;
const TCP_SYN: u8 = 2;
const TCP_ACK: u8 = 16;
const TCP_RST: u8 = 4;
const TCP_PSH: u8 = 8;
const TCP_FIN: u8 = 1;

mod cpu {
    use std::cell::Cell;
    thread_local!(static NOW: Cell<u64> = const { Cell::new(0) });
    pub fn now_nanos() -> u64 {
        NOW.with(|t| t.replace(t.get() + 1_000_001))
    }
}
mod tools {
    pub struct BuildReceipt;
}
mod kvm {
    pub struct VncSession;
    impl VncSession {
        pub fn new() -> Self {
            Self
        }
        pub fn on_accept(&mut self, tx: &mut Vec<u8>) {
            tx.push(1);
        }
        pub fn on_rx(&mut self, _: &mut Vec<u8>, _: &mut Vec<u8>) -> bool {
            true
        }
    }
}

#[derive(Debug, PartialEq)]
struct Reply {
    iface: IfaceId,
    local_ip: [u8; 4],
    seq: u32,
    ack: u32,
    flags: u8,
    options: Vec<u8>,
    data: Vec<u8>,
}

struct NetStack {
    receive: listener::ReceiveStats,
    api_conns: [ApiConn; 2],
    port: u16,
    listeners_enabled: bool,
    requests: Vec<Vec<u8>>,
    replies: Vec<Reply>,
    tx_busy: bool,
    tx_flushes: usize,
    window: u16,
    vr_accepted: u32,
    vr_rx: Vec<Vec<u8>>,
    vr_closed: u32,
}

impl NetStack {
    fn new(port: u16) -> Self {
        Self {
            api_conns: [ApiConn::new(), ApiConn::new()],
            receive: listener::ReceiveStats::default(),
            port,
            listeners_enabled: true,
            requests: vec![],
            replies: vec![],
            tx_busy: false,
            tx_flushes: 0,
            window: u16::MAX,
            vr_accepted: 0,
            vr_rx: vec![],
            vr_closed: 0,
        }
    }
    fn pump_tx(&mut self, idx: usize) {
        self.send_queued(idx, cpu::now_nanos());
    }
    fn vnc_port(&self) -> u16 {
        VNC_PORT
    }
    fn listeners_enabled(&self) -> bool {
        self.listeners_enabled
    }
    fn on_vr_accept(&mut self, idx: usize) {
        self.vr_accepted += 1;
        self.api_conns[idx].vr_conn_id = self.vr_accepted;
    }
    fn on_vr_rx(&mut self, idx: usize) {
        let data = std::mem::take(&mut self.api_conns[idx].rx_buf);
        if !data.is_empty() {
            self.vr_rx.push(data);
        }
    }
    fn on_vr_close(&mut self, idx: usize) {
        if self.api_conns[idx].kind == listener::ConnKind::CranVr
            && self.api_conns[idx].vr_conn_id != 0
        {
            self.api_conns[idx].vr_conn_id = 0;
            self.vr_closed += 1;
        }
    }
    fn reset_api_conn(&mut self, idx: usize) {
        self.on_vr_close(idx);
        self.api_conns[idx].reset();
    }

    fn send_tcp_opts_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        opts: &[u8],
        data: &[u8],
    ) {
        self.replies.push(Reply {
            iface: tuple.iface,
            local_ip: tuple.local_ip,
            seq,
            ack,
            flags,
            options: opts.to_vec(),
            data: data.to_vec(),
        });
    }
    fn send_tcp_on(&mut self, tuple: TcpTuple, seq: u32, ack: u32, flags: u8, data: &[u8]) -> bool {
        if self.tx_busy {
            return false;
        }
        self.send_tcp_opts_on(tuple, seq, ack, flags, &[], data);
        true
    }
    fn send_tcp_queued_on(
        &mut self,
        tuple: TcpTuple,
        seq: u32,
        ack: u32,
        flags: u8,
        data: &[u8],
    ) -> bool {
        self.send_tcp_on(tuple, seq, ack, flags, data)
    }
    fn flush_tx_on(&mut self, _iface: IfaceId) {
        self.tx_flushes += 1;
    }
    fn handle_api_http_request(&mut self, idx: usize) {
        let Some(len) = self.api_conns[idx].complete_http_request_len() else {
            return;
        };
        let req = self.api_conns[idx].rx_buf.drain(..len).collect::<Vec<u8>>();
        let hdrs = core::str::from_utf8(&req)
            .ok()
            .and_then(|s| s.split_once("\r\n\r\n").map(|(h, _)| h))
            .unwrap_or("");
        let keep_alive =
            !self.api_conns[idx].peer_fin_recvd && listener::http_request_wants_keep_alive(hdrs);
        self.api_conns[idx].keep_alive = keep_alive;
        self.api_conns[idx].close_after_tx = !keep_alive;
        self.requests.push(req);
    }
    fn packet_on(
        &mut self,
        iface: IfaceId,
        local_ip: [u8; 4],
        flags: u8,
        seq: u32,
        ack: u32,
        data: &[u8],
    ) {
        let mut h = vec![0; 20];
        h[..2].copy_from_slice(&50001u16.to_be_bytes());
        h[2..4].copy_from_slice(&self.port.to_be_bytes());
        h[4..8].copy_from_slice(&seq.to_be_bytes());
        h[8..12].copy_from_slice(&ack.to_be_bytes());
        h[12] = 80;
        h[13] = flags;
        h[14..16].copy_from_slice(&self.window.to_be_bytes());
        h.extend_from_slice(data);
        self.handle_api_tcp(iface, local_ip, [1; 6], [192, 0, 2, 1], &h);
    }
    fn packet(&mut self, flags: u8, seq: u32, ack: u32, data: &[u8]) {
        self.packet_on(IfaceId(1), [192, 0, 2, 10], flags, seq, ack, data);
    }
    fn packet_from(&mut self, sport: u16, flags: u8, seq: u32, ack: u32, data: &[u8]) {
        let mut h = vec![0; 20];
        h[..2].copy_from_slice(&sport.to_be_bytes());
        h[2..4].copy_from_slice(&self.port.to_be_bytes());
        h[4..8].copy_from_slice(&seq.to_be_bytes());
        h[8..12].copy_from_slice(&ack.to_be_bytes());
        h[12] = 5 << 4;
        h[13] = flags;
        h[14..16].copy_from_slice(&self.window.to_be_bytes());
        h.extend_from_slice(data);
        self.handle_api_tcp(IfaceId(1), [192, 0, 2, 10], [1; 6], [192, 0, 2, 1], &h);
    }
    fn open_from(&mut self, sport: u16, isn: u32) -> u32 {
        self.packet_from(sport, TCP_SYN, isn, 0, &[]);
        self.replies.last().unwrap().seq.wrapping_add(1)
    }
    fn open_on(&mut self, iface: IfaceId, local_ip: [u8; 4], seq: u32) -> u32 {
        self.packet_on(iface, local_ip, TCP_SYN, seq, 0, &[]);
        let reply = self.replies.last().unwrap();
        assert_eq!(reply.iface, iface);
        assert_eq!(reply.local_ip, local_ip);
        assert_eq!(reply.flags, TCP_SYN | TCP_ACK);
        assert_eq!(reply.ack, seq.wrapping_add(1));
        reply.seq.wrapping_add(1)
    }
    fn open(&mut self, seq: u32) -> u32 {
        self.open_on(IfaceId(1), [192, 0, 2, 10], seq)
    }
}

const POST: &[u8] = b"POST /input HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc";

#[test]
fn original_reply_still_opens_connection_after_repeated_syn() {
    let mut n = NetStack::new(API_PORT);
    let ack = n.open(100);
    n.open(100);
    n.packet(TCP_ACK, 101, ack, POST);
    assert_eq!(n.requests, [POST]);
    assert_eq!(n.replies[0], n.replies[1]);
}

#[test]
fn repeated_syn_does_not_discard_received_headers() {
    let mut n = NetStack::new(API_PORT);
    let ack = n.open(100);
    let cut = POST.len() - 3;
    n.packet(TCP_ACK, 101, ack, &POST[..cut]);
    n.packet(TCP_SYN, 100, 0, &[]);
    n.packet(TCP_ACK, 101 + cut as u32, ack, &POST[cut..]);
    assert_eq!(n.requests, [POST]);
}

#[test]
fn retransmission_can_overlap_and_extend_a_partial_post() {
    for isn in [100, u32::MAX - 4] {
        let mut n = NetStack::new(API_PORT);
        let ack = n.open(isn);
        let seq = isn.wrapping_add(1);
        n.packet(TCP_ACK, seq, ack, &POST[..POST.len() - 2]);
        n.packet(TCP_ACK, seq, ack, POST);
        n.packet(TCP_ACK, seq, ack, POST);
        assert_eq!(n.requests, [POST]);
        assert_eq!(
            n.replies.last().unwrap().ack,
            seq.wrapping_add(POST.len() as u32)
        );
    }
}

#[test]
fn delayed_syn_preserves_vnc_session_and_queued_bytes() {
    let mut n = NetStack::new(VNC_PORT);
    let ack = n.open(400);
    n.packet(TCP_ACK, 401, ack, b"hello");
    n.packet(TCP_SYN, 400, 0, &[]);
    assert!(n.api_conns[0].state == ApiConnState::Established);
    assert_eq!(n.api_conns[0].tx_buf, [1]);
    assert_eq!(n.api_conns[0].rx_buf, b"hello");
}

#[test]
fn gap_and_reset_do_not_deliver_partial_request() {
    let mut n = NetStack::new(API_PORT);
    let ack = n.open(100);
    n.packet(TCP_ACK, 120, ack, POST);
    assert_eq!(n.replies.last().unwrap().ack, 101);
    n.packet(TCP_ACK, 101, ack, &POST[..15]);
    n.packet(TCP_RST, 116, ack, &[]);
    n.packet(TCP_ACK, 116, ack, &POST[15..]);
    assert!(n.requests.is_empty());
    let ack = n.open(900);
    n.packet(TCP_ACK, 901, ack, POST);
    assert_eq!(n.requests, [POST]);
}

#[test]
fn duplicate_open_preserves_original_window_negotiation() {
    let mut n = NetStack::new(API_PORT);
    let mut syn = [0u8; 24];
    syn[..2].copy_from_slice(&50001u16.to_be_bytes());
    syn[2..4].copy_from_slice(&API_PORT.to_be_bytes());
    syn[12] = 6 << 4;
    syn[13] = TCP_SYN;
    syn[20..].copy_from_slice(&[3, 3, 0, 1]);
    n.handle_api_tcp(IfaceId(1), [192, 0, 2, 10], [1; 6], [192, 0, 2, 1], &syn);
    // Zero is a valid shift. The retry omits the window scale option.
    n.open(0);
    assert_eq!(n.replies[0], n.replies[1]);
    assert_eq!(n.replies[0].options.len(), 8);
    assert_eq!(n.receive.syn_retries, 1);
}

#[test]
fn out_of_order_fin_cannot_skip_missing_bytes() {
    let mut n = NetStack::new(API_PORT);
    let ack = n.open(50);
    n.packet(TCP_ACK, 51, ack, &POST[..4]);
    n.packet(TCP_ACK | TCP_FIN, 59, ack, &POST[8..]);
    assert!(n.api_conns[0].state == ApiConnState::Established);
    assert_eq!(n.replies.last().unwrap().ack, 55);
    assert_eq!(n.receive.gaps, 1);
    n.packet(TCP_ACK, 53, ack, &POST[2..]);
    assert_eq!(n.requests, [POST]);
    assert_eq!(n.receive.overlaps, 1);
}

#[test]
fn receive_limit_never_acknowledges_dropped_bytes() {
    let mut n = NetStack::new(VNC_PORT);
    let ack = n.open(30);
    n.packet(TCP_ACK, 31, ack, &[]);
    n.api_conns[0].rx_buf.resize(131_072, 0);
    n.packet(TCP_ACK, 31, ack, b"x");
    assert!(n.api_conns[0].state == ApiConnState::Free);
    let reset = n.replies.last().unwrap();
    assert_eq!(reset.ack, 31);
    assert_eq!(reset.flags, TCP_RST | TCP_ACK);
}

#[test]
fn cranvr_listener_accepts_streams_bytes_and_notifies_close() {
    let mut n = NetStack::new(CRANVR_PORT);
    let ack = n.open(700);
    assert_eq!(n.vr_accepted, 0);
    n.packet(TCP_ACK, 701, ack, b"CRNV\x1a\x00");
    assert_eq!(n.vr_accepted, 1);
    assert_eq!(n.vr_rx, vec![b"CRNV\x1a\x00".to_vec()]);
    assert!(n.api_conns[0].rx_buf.is_empty());
    // Delayed SYN must not drop the live CranVR session.
    n.packet(TCP_SYN, 700, 0, &[]);
    assert_eq!(n.vr_closed, 0);
    n.packet(TCP_ACK | TCP_FIN, 707, ack, &[]);
    assert_eq!(n.vr_closed, 1);
    assert!(n.api_conns[0].state == ApiConnState::Free);
}

#[test]
fn listener_isolates_same_peer_port_across_distinct_interfaces() {
    let mut n = NetStack::new(API_PORT);
    let eth_ip = [192, 0, 2, 10];
    let wifi_ip = [192, 0, 2, 20];
    let ack1 = n.open_on(IfaceId(1), eth_ip, 100);
    let ack2 = n.open_on(IfaceId(2), wifi_ip, 200);
    // Resetting interface 1 must not disturb interface 2 even with the same peer IP and port.
    n.packet_on(IfaceId(1), eth_ip, TCP_RST, 101, ack1, &[]);
    assert!(n.api_conns[0].state == ApiConnState::Free);
    assert!(n.api_conns[1].state == ApiConnState::SynRecvd);
    n.packet_on(IfaceId(2), wifi_ip, TCP_ACK, 201, ack2, POST);
    assert_eq!(n.requests, [POST]);
    let last = n.replies.last().unwrap();
    assert_eq!(last.iface, IfaceId(2));
    assert_eq!(last.local_ip, wifi_ip);
}

#[test]
fn listener_ignores_incoming_connections_until_enabled() {
    let mut n = NetStack::new(API_PORT);
    n.listeners_enabled = false;
    n.packet(TCP_SYN, 400, 0, &[]);
    assert!(n.replies.is_empty());
    assert!(n.api_conns[0].state == ApiConnState::Free);
    n.listeners_enabled = true;
    let ack = n.open(400);
    n.packet(TCP_ACK, 401, ack, POST);
    assert_eq!(n.requests, [POST]);
}

#[test]
fn fin_after_the_last_ack_still_gets_an_answer() {
    for (client_seq, data) in [(700, &b""[..]), (u32::MAX - 1, &b"xy"[..])] {
        let mut n = NetStack::new(API_PORT);
        let seq = n.open(client_seq);
        let first = client_seq.wrapping_add(1);
        n.packet(TCP_ACK, first, seq, &[]);
        // The server sent its FIN. The client confirms it and closes its own side later.
        n.api_conns[0].state = ApiConnState::FinWait;
        n.api_conns[0].our_una = seq.wrapping_add(1);
        n.packet(TCP_ACK, first, seq.wrapping_add(1), &[]);
        assert!(n.api_conns[0].state == ApiConnState::Free);
        n.replies.clear();
        // The second FIN is a repeat, as if the first answer was lost.
        for _ in 0..2 {
            n.packet(TCP_ACK | TCP_FIN, first, seq.wrapping_add(1), data);
            let reply = n.replies.pop().expect("the client waits for this ACK");
            assert_eq!((reply.flags, reply.seq), (TCP_ACK, seq.wrapping_add(1)));
            assert_eq!(reply.ack, first.wrapping_add(data.len() as u32 + 1));
        }
        assert!(n.requests.is_empty() && n.replies.is_empty());
        assert!(n.api_conns.iter().all(|c| c.state == ApiConnState::Free));
    }
}

#[test]
fn packets_without_a_connection_get_no_other_answer() {
    let mut n = NetStack::new(API_PORT);
    for flags in [
        TCP_ACK,
        TCP_RST,
        TCP_RST | TCP_ACK,
        TCP_FIN,
        TCP_FIN | TCP_ACK | TCP_RST,
        TCP_SYN | TCP_FIN | TCP_ACK,
    ] {
        n.packet(flags, 700, 900, &[]);
        assert!(n.replies.is_empty(), "flags {flags}");
    }
}

const SEGMENT: usize = 600;

fn download() -> (NetStack, u32) {
    let mut n = NetStack::new(API_PORT);
    let ack = n.open(100);
    n.packet(TCP_ACK, 101, ack, &[]);
    n.replies.clear();
    let c = &mut n.api_conns[0];
    c.peer_mss = SEGMENT;
    c.tx_buf = (1..=6).flat_map(|i| [i; SEGMENT]).collect();
    n.pump_tx(0);
    assert_eq!(n.replies.len(), 6);
    let second = n.replies[1].seq;
    n.replies.clear();
    // The receiver got the first segment. The second one was lost.
    n.packet(TCP_ACK, 101, second, &[]);
    (n, second)
}

#[test]
fn a_gap_repeats_one_segment_and_preserves_the_cumulative_ack() {
    let (mut n, second) = download();
    let end = n.api_conns[0].our_nxt();
    let start = n.api_conns[0].last_tx_ns;
    for _ in 0..2 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    assert!(n.replies.is_empty());
    n.packet(TCP_ACK, 101, second, &[]);
    assert_eq!(n.replies.len(), 1);
    let reply = &n.replies[0];
    assert_eq!((reply.seq, reply.ack), (second, 101));
    assert_eq!(reply.data, [2; SEGMENT]);
    assert!(n.api_conns[0].last_tx_ns - start < 150_000_000);
    for _ in 0..6 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    assert_eq!(n.replies.len(), 1);
    assert_eq!(n.api_conns[0].our_nxt(), end);
    n.packet(TCP_ACK, 101, end, &[]);
    assert!(n.api_conns[0].tx_buf.is_empty());
}

#[test]
fn a_busy_nic_retries_the_gap_without_waiting_for_another_ack() {
    let (mut n, second) = download();
    let before = n.api_conns[0].last_tx_ns;
    n.tx_busy = true;
    for _ in 0..3 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    assert_eq!(n.api_conns[0].last_tx_ns, before);
    n.tx_busy = false;
    n.pump_tx(0);
    assert_eq!(n.replies.len(), 1);
    assert_eq!(n.replies[0].seq, second);
    assert_eq!(n.replies[0].data, [2; SEGMENT]);
}

#[test]
fn window_changes_and_stale_acks_do_not_report_a_gap() {
    let (mut n, second) = download();
    for window in [8000, 7000, 6000, 0, 0, 0, 0, 6000] {
        n.window = window;
        n.packet(TCP_ACK, 101, second, &[]);
    }
    for _ in 0..3 {
        n.packet(TCP_ACK, 101, second - 1, &[]);
        n.packet(TCP_ACK, 101, n.api_conns[0].our_nxt() + 1, &[]);
    }
    assert!(n.replies.is_empty());
    for _ in 0..2 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    let third = second + SEGMENT as u32;
    n.packet(TCP_ACK, 101, third, &[]);
    n.packet(TCP_ACK, 101, third, &[]);
    assert!(n.replies.is_empty());
    for _ in 0..2 {
        n.packet(TCP_ACK, 101, third, &[]);
    }
    assert_eq!(n.replies.len(), 1);
    assert_eq!(n.replies[0].data, [3; SEGMENT]);
}

#[test]
fn loss_without_duplicate_acks_still_has_a_timeout() {
    let (mut n, second) = download();
    let start = n.api_conns[0].last_tx_ns;
    n.send_queued(0, start + 149_999_999);
    assert!(n.replies.is_empty());
    n.send_queued(0, start + 150_000_000);
    assert_eq!(n.replies[0].seq, second);
    assert_eq!(n.replies[0].data, [2; SEGMENT]);
}

#[test]
fn data_and_a_closed_window_do_not_trigger_a_retry() {
    let (mut n, second) = download();
    for seq in 101..105 {
        n.packet(TCP_ACK, seq, second, b"x");
    }
    assert!(n.replies.iter().all(|r| r.data.is_empty()));
    n.replies.clear();
    n.window = 0;
    for _ in 0..4 {
        n.packet(TCP_ACK, 105, second, &[]);
    }
    assert!(n.replies.is_empty());
    let due = n.api_conns[0].last_tx_ns + 150_000_000;
    n.tx_busy = true;
    n.send_queued(0, due);
    assert_eq!(n.api_conns[0].our_nxt(), second);
    n.tx_busy = false;
    n.send_queued(0, due + 1);
    assert_eq!(n.replies.len(), 1);
    assert_eq!(
        (n.replies[0].seq, &n.replies[0].data[..]),
        (second, &[2][..])
    );
}

#[test]
fn a_lost_retry_falls_back_to_the_timer() {
    let (mut n, second) = download();
    for _ in 0..3 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    assert_eq!(n.replies.len(), 1);
    n.replies.clear();
    let due = n.api_conns[0].last_tx_ns + 150_000_000;
    n.send_queued(0, due - 1);
    assert!(n.replies.is_empty());
    n.send_queued(0, due);
    assert_eq!(n.replies[0].seq, second);
    assert_eq!(n.replies[0].data, [2; SEGMENT]);
}

#[test]
fn multiple_losses_in_one_burst_recover_on_partial_ack_without_rto() {
    let (mut n, second) = download();
    let end = n.api_conns[0].our_nxt();
    let third = second.wrapping_add(SEGMENT as u32);
    let start = n.api_conns[0].last_tx_ns;

    // Segments 2 AND 4 were lost in the same burst. Three dupacks for segment 2 trigger fast
    // retransmit of segment 2 while remembering recover_seq = end.
    for _ in 0..3 {
        n.packet(TCP_ACK, 101, second, &[]);
    }
    assert_eq!(n.replies.len(), 1);
    assert_eq!(
        (n.replies[0].seq, &n.replies[0].data[..]),
        (second, &[2; SEGMENT][..])
    );
    n.replies.clear();

    // Receiver gets segment 2 and sends a PARTIAL ACK covering segments 2 and 3, stopping at
    // missing segment 4. NewReno must retransmit segment 4 immediately without 3 more dupacks
    // or waiting 150 ms RTO!
    let fourth = third.wrapping_add(SEGMENT as u32);
    n.packet(TCP_ACK, 101, fourth, &[]);
    assert_eq!(n.replies.len(), 1);
    assert_eq!(
        (n.replies[0].seq, &n.replies[0].data[..]),
        (fourth, &[4; SEGMENT][..])
    );
    assert!(n.api_conns[0].last_tx_ns - start < 150_000_000);
    n.replies.clear();

    // Full ACK covering recover_seq exits recovery cleanly and drains tx_buf.
    n.packet(TCP_ACK, 101, end, &[]);
    assert!(n.api_conns[0].tx_buf.is_empty());
    assert!(n.replies.is_empty());
}

#[test]
fn large_burst_exceeds_93_kib_uses_512_kib_window_and_batches_tx_flushes() {
    let mut n = NetStack::new(API_PORT);
    // Negotiate WScale=4 so peer window u16::MAX << 4 = ~1 MiB (exceeds 512 KiB cap).
    let mut syn = [0u8; 24];
    syn[..2].copy_from_slice(&50001u16.to_be_bytes());
    syn[2..4].copy_from_slice(&API_PORT.to_be_bytes());
    syn[4..8].copy_from_slice(&100u32.to_be_bytes());
    syn[12] = 6 << 4;
    syn[13] = TCP_SYN;
    syn[14..16].copy_from_slice(&u16::MAX.to_be_bytes());
    syn[20..].copy_from_slice(&[3, 3, 4, 1]);
    n.handle_api_tcp(IfaceId(1), [192, 0, 2, 10], [1; 6], [192, 0, 2, 1], &syn);
    let our_ack = n.replies[0].seq.wrapping_add(1);
    n.packet(TCP_ACK, 101, our_ack, &[]);
    n.replies.clear();
    n.tx_flushes = 0;

    // Queue 1 MiB payload and run ONE send_queued pass.
    n.api_conns[0].tx_buf = vec![0x5Au8; 1024 * 1024];
    n.pump_tx(0);
    // Must exceed the old 64-segment (93 KiB) cap and batch into a single flush_tx_on call.
    assert_eq!(n.replies.len(), 256);
    assert_eq!(n.tx_flushes, 1);
    let first_pass_bytes: usize = n.replies.iter().map(|r| r.data.len()).sum();
    assert_eq!(first_pass_bytes, 256 * TCP_MSS);

    // A second pass without any ACK yet continues filling up to the 512 KiB in-flight cap.
    n.replies.clear();
    n.pump_tx(0);
    let second_pass_bytes: usize = n.replies.iter().map(|r| r.data.len()).sum();
    assert_eq!(first_pass_bytes + second_pass_bytes, 512 * 1024);
    assert_eq!(n.tx_flushes, 2);
}

#[test]
fn http_keep_alive_handles_sequential_and_pipelined_requests_and_respects_close() {
    assert!(listener::http_request_wants_keep_alive(
        "GET /health HTTP/1.1\r\nHost: x"
    ));
    assert!(!listener::http_request_wants_keep_alive(
        "GET /health HTTP/1.1\r\nConnection: close"
    ));
    assert!(!listener::http_request_wants_keep_alive(
        "GET /health HTTP/1.0\r\nHost: x"
    ));
    assert!(listener::http_request_wants_keep_alive(
        "GET /health HTTP/1.0\r\nConnection: keep-alive"
    ));
    assert!(!listener::http_request_wants_keep_alive(
        "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked"
    ));

    let mut n = NetStack::new(API_PORT);
    let ack = n.open(100);
    let req1 = b"GET /health HTTP/1.1\r\nHost: a\r\n\r\n";
    let req2 = b"POST /input HTTP/1.1\r\nContent-Length: 2\r\n\r\nhi";
    let req3 = b"GET /done HTTP/1.1\r\nConnection: close\r\n\r\n";

    // Send req1 and req2 pipelined in one TCP segment. Only req1 runs while response 1 is queued.
    let mut both = Vec::new();
    both.extend_from_slice(req1);
    both.extend_from_slice(req2);
    // Prime response 1 manually after req1 dispatches, simulating live TX in flight.
    n.packet(TCP_ACK, 101, ack, req1);
    assert_eq!(n.requests, vec![req1.to_vec()]);
    assert!(!n.api_conns[0].close_after_tx);
    assert!(n.api_conns[0].keep_alive);
    n.api_conns[0].tx_buf = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec();
    n.pump_tx(0);
    let after_resp1 = n.api_conns[0].our_nxt();

    // Send req2 + req3 pipelined while resp1 is still unacked -> held in rx_buf until resp1 ACKs.
    let mut pipe = Vec::new();
    pipe.extend_from_slice(req2);
    pipe.extend_from_slice(req3);
    n.packet(TCP_ACK, 101 + req1.len() as u32, ack, &pipe);
    assert_eq!(n.requests.len(), 1); // still waiting for resp1 to drain

    // ACK resp1 -> drains tx_buf and immediately dispatches req2!
    n.packet(
        TCP_ACK,
        101 + (req1.len() + pipe.len()) as u32,
        after_resp1,
        &[],
    );
    assert_eq!(n.requests.len(), 2);
    assert_eq!(n.requests[1], req2);
    assert!(!n.api_conns[0].close_after_tx);

    // Queue & ACK resp2 -> immediately dispatches req3 which requests Connection: close!
    n.api_conns[0].tx_buf = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec();
    n.pump_tx(0);
    let after_resp2 = n.api_conns[0].our_nxt();
    n.packet(
        TCP_ACK,
        101 + (req1.len() + pipe.len()) as u32,
        after_resp2,
        &[],
    );
    assert_eq!(n.requests.len(), 3);
    assert_eq!(n.requests[2], req3);
    assert!(n.api_conns[0].close_after_tx);
}

#[test]
fn idle_keep_alive_slot_evicts_gracefully_when_connection_table_is_full() {
    let mut n = NetStack::new(API_PORT);
    // Fill both slots of our 2-slot mock NetStack with idle HTTP keep-alive connections.
    for (sport, isn) in [(51001, 100), (51002, 200)] {
        let seq = n.open_from(sport, isn);
        n.packet_from(sport, TCP_ACK, isn + 1, seq, &[]);
    }
    assert_eq!(n.receive.full, 0);
    n.replies.clear();

    // Third client arrives: oldest idle slot (51001) gets graceful FIN|ACK and is reused.
    n.packet_from(51003, TCP_SYN, 300, 0, &[]);

    assert_eq!(n.receive.full, 0);
    assert_eq!(n.replies.len(), 2);
    assert_eq!(n.replies[0].flags, TCP_ACK | TCP_FIN);
    assert_eq!(n.replies[1].flags, TCP_SYN | TCP_ACK);
    assert_eq!(n.api_conns[0].tuple.peer_port, 51003);
    assert_eq!(n.api_conns[1].tuple.peer_port, 51002);
}

#[test]
fn stale_keep_alive_data_after_server_reset_receives_immediate_rst() {
    let mut n = NetStack::new(API_PORT);
    // Simulate a client sending an HTTP request on a pooled socket whose server state was reset
    // (e.g. after link DOWN/UP or idle expiry): server replies with RST(seq = ack_num).
    n.packet(
        TCP_ACK | TCP_PSH,
        500,
        9999,
        b"GET /health HTTP/1.1\r\n\r\n",
    );
    assert_eq!(n.replies.len(), 1);
    assert_eq!((n.replies[0].flags, n.replies[0].seq), (TCP_RST, 9999));
}

#[test]
fn silent_half_open_syn_flood_cannot_hold_all_slots() {
    let mut n = NetStack::new(API_PORT);
    // Silent client fills all slots with bare SYNs and never sends ACK.
    n.packet_from(52001, TCP_SYN, 100, 0, &[]);
    n.packet_from(52002, TCP_SYN, 200, 0, &[]);
    assert!(
        n.api_conns
            .iter()
            .all(|c| c.state == ApiConnState::SynRecvd)
    );
    n.replies.clear();

    // Real client arrives: oldest SynRecvd (52001) is reclaimed silently (no FIN) and request works.
    let our_seq = n.open_from(52003, 300);
    assert_eq!(n.receive.full, 0);
    assert_eq!(n.replies.len(), 1);
    assert_eq!(n.replies[0].flags, TCP_SYN | TCP_ACK);
    n.packet_from(52003, TCP_ACK, 301, our_seq, POST);
    assert_eq!(n.requests, [POST]);
}

#[test]
fn silent_established_slot_evicts_before_warm_keep_alive() {
    let mut n = NetStack::new(API_PORT);
    // Slot 0: real client warms a persistent keep-alive connection.
    let seq1 = n.open_from(53001, 100);
    let req = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    n.packet_from(53001, TCP_ACK, 101, seq1, req);
    assert!(n.api_conns[0].keep_alive);

    // Slot 1: silent client finishes handshake later and sends nothing.
    let seq2 = n.open_from(53002, 200);
    n.packet_from(53002, TCP_ACK, 201, seq2, &[]);
    assert!(!n.api_conns[1].keep_alive);
    n.replies.clear();

    // Third client arrives: silent slot 1 (Tier 2) is evicted even though slot 0 is older (Tier 3).
    n.packet_from(53003, TCP_SYN, 300, 0, &[]);
    assert_eq!(n.receive.full, 0);
    assert_eq!(n.api_conns[0].tuple.peer_port, 53001);
    assert_eq!(n.api_conns[1].tuple.peer_port, 53003);
    assert_eq!(n.replies[0].flags, TCP_ACK | TCP_FIN);
    assert_eq!(n.replies[1].flags, TCP_SYN | TCP_ACK);
}

#[test]
fn active_http_connections_are_never_evicted_when_table_is_full() {
    let mut n = NetStack::new(API_PORT);
    for (sport, isn) in [(54001, 100), (54002, 200)] {
        let s = n.open_from(sport, isn);
        n.packet_from(sport, TCP_ACK, isn + 1, s, &POST[..10]);
    }
    n.replies.clear();
    n.packet_from(54003, TCP_SYN, 300, 0, &[]);
    assert_eq!(n.receive.full, 1);
    assert!(n.replies.is_empty());
    assert_eq!(n.api_conns[0].tuple.peer_port, 54001);
    assert_eq!(n.api_conns[1].tuple.peer_port, 54002);
}
