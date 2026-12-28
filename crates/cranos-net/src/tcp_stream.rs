//! Pure outbound TCP stream state machine with out-of-order segment reassembly,
//! TCP SYN port-scan classifier, and ICMP ping RTT collector.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_net_process_hotpath::{ParsedTcpSegment, parse_tcp_mss_option};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_ping_summary_into, write_net_tcp_scan_summary_into,
};

use crate::device::{TCP_MSS, TcpTuple};
use crate::wire::{
    ETH_TYPE_IPV4, IP_PROTO_TCP, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN, parse_tcp_ipv4_frame,
};

/// Standard 4-byte TCP SYN MSS option advertising `1460` bytes.
pub const TCP_SYN_MSS_OPT: [u8; 4] = [2u8, 4, 0x05, 0xB4];

/// Result of inspecting an inbound frame during a client TCP SYN handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandshakeStep {
    /// Peer replied with matching `SYN|ACK`; carry the established peer sequence and MSS.
    Established {
        /// Next expected peer sequence number (`seg.seq + 1`).
        peer_seq: u32,
        /// Negotiated peer MSS clamped to [`TCP_MSS`].
        peer_mss: usize,
    },
    /// Peer explicitly refused the connection with `RST`.
    Refused,
    /// Frame did not match this handshake tuple.
    Ignored,
}

/// Classifies an Ethernet frame against a pending client SYN handshake.
pub fn classify_syn_reply(frame: &[u8], dst_ip: [u8; 4], dport: u16, sport: u16) -> HandshakeStep {
    let Some(seg) = parse_tcp_ipv4_frame(frame) else {
        return HandshakeStep::Ignored;
    };
    classify_syn_segment(&seg, dst_ip, dport, sport)
}

/// Classifies an already-parsed TCP/IPv4 frame against a pending client SYN handshake.
pub fn classify_syn_segment(
    seg: &ParsedTcpSegment<'_>,
    dst_ip: [u8; 4],
    dport: u16,
    sport: u16,
) -> HandshakeStep {
    if seg.src_ip != dst_ip || seg.src_port != dport || seg.dst_port != sport {
        return HandshakeStep::Ignored;
    }
    if (seg.flags & (TCP_SYN | TCP_ACK)) == (TCP_SYN | TCP_ACK) {
        HandshakeStep::Established {
            peer_seq: seg.seq.wrapping_add(1),
            peer_mss: parse_tcp_mss_option(seg.options, TCP_MSS),
        }
    } else if (seg.flags & TCP_RST) != 0 {
        HandshakeStep::Refused
    } else {
        HandshakeStep::Ignored
    }
}

/// Outcome of ingesting one inbound TCP segment into [`TcpStreamCore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpIngestResult {
    /// Acknowledgment number from the segment header if `ACK` was set.
    pub ack: Option<u32>,
    /// `true` when the caller should transmit an `ACK` packet back to the peer.
    pub need_ack: bool,
}

/// Pure, hardware-independent state machine for an established outbound IPv4 TCP stream.
///
/// Handles in-order data, partially overlapping retransmissions, bounded out-of-order
/// buffering (up to 32 segments within a 128 KiB window), `FIN`/`RST` transitions, and
/// outbound segment slicing.
pub struct TcpStreamCore {
    /// Connection 6-tuple.
    pub tuple: TcpTuple,
    /// Next outbound sequence number.
    pub our_seq: u32,
    /// Next expected inbound peer sequence number.
    pub peer_seq: u32,
    /// Effective peer maximum segment size.
    pub peer_mss: usize,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    ooo: Vec<(u32, Vec<u8>)>,
    fin_seq: Option<u32>,
    peer_closed: bool,
    closed: bool,
}

impl TcpStreamCore {
    /// Creates an established stream state immediately after receiving `SYN|ACK`.
    pub fn established(tuple: TcpTuple, our_seq: u32, peer_seq: u32, peer_mss: usize) -> Self {
        Self {
            tuple,
            our_seq,
            peer_seq,
            peer_mss: peer_mss.clamp(536, TCP_MSS),
            rx_buf: Vec::new(),
            rx_pos: 0,
            ooo: Vec::new(),
            fin_seq: None,
            peer_closed: false,
            closed: false,
        }
    }

    /// Returns `true` when the peer sent `FIN` (at the contiguous boundary) or `RST`.
    pub fn is_peer_closed(&self) -> bool {
        self.peer_closed
    }

    /// Returns `true` when [`Self::mark_closed`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Marks the local half closed; returns `true` only on the first call (caller should send `FIN|ACK`).
    pub fn mark_closed(&mut self) -> bool {
        if self.closed {
            return false;
        }
        self.closed = true;
        true
    }

    /// Advances `our_seq` by one for an outgoing `FIN`.
    pub fn advance_fin_seq(&mut self) {
        self.our_seq = self.our_seq.wrapping_add(1);
    }

    /// Returns `true` when unread contiguous bytes are available in the receive buffer.
    pub fn has_rx_data(&self) -> bool {
        self.rx_pos < self.rx_buf.len()
    }

    /// Returns the number of buffered out-of-order segments awaiting an earlier gap.
    pub fn ooo_len(&self) -> usize {
        self.ooo.len()
    }

    /// Reads contiguous received bytes into `out`, compacting the buffer once drained.
    pub fn read_buffered(&mut self, out: &mut [u8]) -> usize {
        if out.is_empty() || self.rx_pos >= self.rx_buf.len() {
            return 0;
        }
        let take = (self.rx_buf.len() - self.rx_pos).min(out.len());
        out[..take].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + take]);
        self.rx_pos += take;
        if self.rx_pos == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_pos = 0;
        }
        take
    }

    /// Prepares the next outbound segment from `data[off..]`, advancing `our_seq`.
    /// Returns `(seg_seq, seg_end, flags, chunk)`.
    pub fn next_tx_chunk<'a>(&mut self, data: &'a [u8], off: usize) -> (u32, u32, u8, &'a [u8]) {
        let take = (data.len() - off).min(self.peer_mss);
        let chunk = &data[off..off + take];
        let seg_seq = self.our_seq;
        let seg_end = seg_seq.wrapping_add(take as u32);
        let flags = if off + take >= data.len() {
            TCP_ACK | TCP_PSH
        } else {
            TCP_ACK
        };
        self.our_seq = seg_end;
        (seg_seq, seg_end, flags, chunk)
    }

    /// Returns `true` when cumulative `ack` covers `seg_end` using RFC 1982 wraparound arithmetic.
    pub fn ack_covers(ack: u32, seg_end: u32) -> bool {
        ack.wrapping_sub(seg_end) < 0x8000_0000
    }

    /// Checks whether raw Ethernet `frame` carries a TCP segment matching `self.tuple`,
    /// returning the raw TCP slice when matched.
    pub fn match_eth_frame<'a>(&self, frame: &'a [u8]) -> Option<&'a [u8]> {
        if frame.len() < 54 || u16::from_be_bytes([frame[12], frame[13]]) != ETH_TYPE_IPV4 {
            return None;
        }
        let ip = &frame[14..];
        let ihl = ((ip[0] & 0x0F) as usize) * 4;
        let tlen = (u16::from_be_bytes([ip[2], ip[3]]) as usize).min(ip.len());
        if ip[9] != IP_PROTO_TCP || ip[12..16] != self.tuple.peer_ip || tlen < ihl + 20 {
            return None;
        }
        let tcp = &ip[ihl..tlen];
        if u16::from_be_bytes([tcp[0], tcp[1]]) == self.tuple.peer_port
            && u16::from_be_bytes([tcp[2], tcp[3]]) == self.tuple.local_port
        {
            Some(tcp)
        } else {
            None
        }
    }

    /// Ingests one matched raw TCP segment slice (`tcp[0..]` starting at the TCP header).
    pub fn ingest_tcp(&mut self, tcp: &[u8]) -> TcpIngestResult {
        if tcp.len() < 20 {
            return TcpIngestResult {
                ack: None,
                need_ack: false,
            };
        }
        let fl = tcp[13];
        if (fl & TCP_RST) != 0 {
            self.peer_closed = true;
            return TcpIngestResult {
                ack: None,
                need_ack: false,
            };
        }
        let ack = if (fl & TCP_ACK) != 0 {
            Some(u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]))
        } else {
            None
        };
        let doff = ((tcp[12] >> 4) as usize) * 4;
        if doff < 20 || doff > tcp.len() {
            return TcpIngestResult {
                ack,
                need_ack: false,
            };
        }
        let data = &tcp[doff..];
        let rseq = u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]);
        if (fl & TCP_FIN) != 0 {
            self.fin_seq = Some(rseq.wrapping_add(data.len() as u32));
        }

        let mut need_ack = false;
        if !data.is_empty() {
            let diff = rseq.wrapping_sub(self.peer_seq) as i32;
            if diff == 0 {
                self.rx_buf.extend_from_slice(data);
                self.peer_seq = self.peer_seq.wrapping_add(data.len() as u32);
                self.drain_ooo();
                need_ack = true;
            } else if diff < 0 {
                let overlap = (-diff) as usize;
                if overlap < data.len() {
                    let tail = &data[overlap..];
                    self.rx_buf.extend_from_slice(tail);
                    self.peer_seq = self.peer_seq.wrapping_add(tail.len() as u32);
                    self.drain_ooo();
                }
                need_ack = true;
            } else if (diff as usize) < 131_072 && self.ooo.len() < 32 {
                if !self.ooo.iter().any(|(s, _)| *s == rseq) {
                    self.ooo.push((rseq, data.to_vec()));
                }
                need_ack = true;
            }
        }
        if let Some(fseq) = self.fin_seq
            && self.peer_seq == fseq
            && !self.peer_closed
        {
            self.peer_seq = self.peer_seq.wrapping_add(1);
            self.peer_closed = true;
            need_ack = true;
        }
        TcpIngestResult { ack, need_ack }
    }

    fn drain_ooo(&mut self) {
        loop {
            let mut progressed = false;
            let mut i = 0usize;
            while i < self.ooo.len() {
                let diff = self.ooo[i].0.wrapping_sub(self.peer_seq) as i32;
                if diff <= 0 {
                    let (_, seg) = self.ooo.swap_remove(i);
                    let overlap = (-diff) as usize;
                    if overlap < seg.len() {
                        let tail = &seg[overlap..];
                        self.rx_buf.extend_from_slice(tail);
                        self.peer_seq = self.peer_seq.wrapping_add(tail.len() as u32);
                        progressed = true;
                    }
                } else {
                    i += 1;
                }
            }
            if !progressed {
                break;
            }
        }
    }
}

/// Classification of one probed port during a raw TCP SYN scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortProbeState {
    /// Port responded with `SYN|ACK`.
    Open,
    /// Port responded with `RST`.
    Closed,
    /// No response before timeout.
    Filtered,
}

/// Accumulates TCP SYN port scan results and renders the summary string.
pub struct PortScanCollector {
    open: [u16; 24],
    open_count: usize,
    closed: usize,
    filtered: usize,
}

impl Default for PortScanCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl PortScanCollector {
    /// Creates an empty port scan accumulator.
    pub const fn new() -> Self {
        Self {
            open: [0; 24],
            open_count: 0,
            closed: 0,
            filtered: 0,
        }
    }

    /// Records the outcome of probing `port`.
    pub fn record(&mut self, port: u16, state: PortProbeState) {
        match state {
            PortProbeState::Open => {
                if self.open_count < self.open.len() {
                    self.open[self.open_count] = port;
                    self.open_count += 1;
                }
            }
            PortProbeState::Closed => self.closed += 1,
            PortProbeState::Filtered => self.filtered += 1,
        }
    }

    /// Returns the slice of open ports discovered.
    pub fn open_ports(&self) -> &[u16] {
        &self.open[..self.open_count]
    }

    /// Formats the scan summary line for `target` (`dst_ip`).
    pub fn format_summary(&self, target: &str, dst_ip: [u8; 4]) -> String {
        let mut out = String::with_capacity(target.len() + 72 + self.open_count * 7);
        write_net_tcp_scan_summary_into(
            target,
            dst_ip,
            &self.open[..self.open_count],
            self.closed,
            self.filtered,
            &mut out,
        );
        out
    }
}

/// Collects microsecond ICMP echo RTT samples and formats the summary line.
pub struct PingCollector {
    rtts_us: [u64; 8],
    count: usize,
}

impl Default for PingCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl PingCollector {
    /// Creates an empty ping RTT collector.
    pub const fn new() -> Self {
        Self {
            rtts_us: [0; 8],
            count: 0,
        }
    }

    /// Records one measured round-trip latency in microseconds.
    pub fn record_us(&mut self, rtt_us: u64) {
        if self.count < self.rtts_us.len() {
            self.rtts_us[self.count] = rtt_us;
            self.count += 1;
        }
    }

    /// Returns the recorded RTT samples in microseconds.
    pub fn samples_us(&self) -> &[u64] {
        &self.rtts_us[..self.count]
    }

    /// Formats the human-readable ping summary for `sent` echo probes.
    pub fn format_summary(&self, target: &str, dst_ip: [u8; 4], sent: usize) -> String {
        let mut out = String::with_capacity(target.len() + 96);
        write_net_ping_summary_into(target, dst_ip, sent, &self.rtts_us[..self.count], &mut out);
        out
    }
}
