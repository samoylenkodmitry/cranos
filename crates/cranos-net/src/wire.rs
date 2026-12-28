//! L2/L3/L4 Ethernet, ARP, IPv4, ICMP, UDP, TCP, Wake-on-LAN, DNS, beacon, and PCAP wire codecs.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

pub use cranos_runtime::http_wire::{
    MAX_ETH_FRAME, MAX_ICMP_PAYLOAD, StackStr, UdpFrameSpec, build_icmp_echo_reply_into,
    build_udp_ipv4_eth_frame_into, format_ipv4_buf, format_mac_buf, write_ipv4, write_mac,
};
pub use cranos_runtime::kernel_core_loop_hotpath::encode_dns_a_query_into;
pub use cranos_runtime::kernel_net_process_hotpath::{
    ARP_ETH_FRAME_LEN, ArpFrameSpec, ETH_TYPE_WOL, Ipv4RawFrameSpec, PING_ICMP_LEN,
    TcpEthFrameSpec, WOL_MAGIC_LEN, build_arp_eth_frame_into, build_eth_frame_into,
    build_icmp_echo_request_into, build_ipv4_raw_eth_frame_into, build_tcp_ipv4_eth_frame_into,
    build_wol_magic_into, parse_arp_packet, parse_icmp_ipv4_frame, parse_ipv4_addr,
    parse_ipv4_packet, parse_mac_addr, parse_tcp_ipv4_frame, parse_tcp_mss_option,
    write_arp_scan_line_into, write_sniff_frame_desc_into, write_wol_status_into,
};
pub use cranos_runtime::net_tasks::parse_dns_a_record;

use crate::device::{API_PORT, BUF_SIZE};

/// EtherType for IPv4 packets.
pub const ETH_TYPE_IPV4: u16 = 0x0800;
/// EtherType for ARP packets.
pub const ETH_TYPE_ARP: u16 = 0x0806;
/// IPv4 protocol number for ICMP.
pub const IP_PROTO_ICMP: u8 = 1;
/// IPv4 protocol number for TCP.
pub const IP_PROTO_TCP: u8 = 6;
/// IPv4 protocol number for UDP.
pub const IP_PROTO_UDP: u8 = 17;

/// TCP FIN control flag.
pub const TCP_FIN: u8 = 0x01;
/// TCP SYN control flag.
pub const TCP_SYN: u8 = 0x02;
/// TCP RST control flag.
pub const TCP_RST: u8 = 0x04;
/// TCP PSH control flag.
pub const TCP_PSH: u8 = 0x08;
/// TCP ACK control flag.
pub const TCP_ACK: u8 = 0x10;

/// Maximum cap for in-memory PCAP capture output (512 KiB).
pub const MAX_PCAP_BYTES: usize = 512 * 1024;

/// Decoded Ethernet II frame header and payload view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EthFrameView<'a> {
    /// Destination MAC address.
    pub dst_mac: [u8; 6],
    /// Source MAC address.
    pub src_mac: [u8; 6],
    /// Big-endian EtherType value.
    pub eth_type: u16,
    /// Frame payload following the 14-byte Ethernet header.
    pub payload: &'a [u8],
}

/// Parses a 14-byte Ethernet II header, returning `None` if `frame.len() < 14`.
pub fn parse_eth_header(frame: &[u8]) -> Option<EthFrameView<'_>> {
    if frame.len() < 14 {
        return None;
    }
    let mut dst_mac = [0u8; 6];
    let mut src_mac = [0u8; 6];
    dst_mac.copy_from_slice(&frame[0..6]);
    src_mac.copy_from_slice(&frame[6..12]);
    let eth_type = u16::from_be_bytes([frame[12], frame[13]]);
    Some(EthFrameView {
        dst_mac,
        src_mac,
        eth_type,
        payload: &frame[14..],
    })
}

/// Formats an IPv4 address in dotted-quad notation (`a.b.c.d`).
pub fn format_ip(ip: [u8; 4]) -> String {
    let mut buf = [0u8; 15];
    let n = format_ipv4_buf(ip, &mut buf);
    String::from(core::str::from_utf8(&buf[..n]).unwrap_or("0.0.0.0"))
}

/// Formats a 6-byte MAC address in lowercase colon-separated hex (`aa:bb:cc:dd:ee:ff`).
pub fn format_mac(mac: [u8; 6]) -> String {
    let mut buf = [0u8; 17];
    format_mac_buf(mac, &mut buf);
    String::from(core::str::from_utf8(&buf).unwrap_or("00:00:00:00:00:00"))
}

/// Parses a dotted-quad IPv4 address string.
pub fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    parse_ipv4_addr(s)
}

/// Parses a colon- or dash-separated 6-byte MAC address string.
pub fn parse_mac(s: &str) -> Option<[u8; 6]> {
    parse_mac_addr(s)
}

/// Formats the UDP port 9999 boot discovery beacon payload into a stack buffer.
pub fn build_beacon_message(
    ip: [u8; 4],
    mac: [u8; 6],
    vnc_port: u16,
    link_up: bool,
    speed_mbps: u32,
    driver: &str,
) -> StackStr<160> {
    let mut msg = StackStr::<160>::new();
    let _ = write!(msg, "CRANOS v0.10 ip=");
    let _ = write_ipv4(&mut msg, ip);
    let _ = write!(msg, " http={API_PORT} vnc={vnc_port} mac=");
    let _ = write_mac(&mut msg, mac);
    let _ = writeln!(
        msg,
        " link={}({speed_mbps}) nic={driver}",
        if link_up { "UP" } else { "DOWN" },
    );
    msg
}

/// Wireshark-compatible little-endian libpcap (`0xA1B2C3D4`, `LINKTYPE_ETHERNET = 1`) writer.
pub struct PcapWriter {
    buf: Vec<u8>,
    max_bytes: usize,
    packet_count: usize,
}

impl PcapWriter {
    /// Initializes a libpcap buffer with its 24-byte global header and `max_bytes` cap.
    pub fn new(max_bytes: usize) -> Self {
        let cap = max_bytes.clamp(24, 65_536);
        let mut buf = Vec::with_capacity(cap);
        buf.extend_from_slice(&0xA1B2_C3D4u32.to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(BUF_SIZE as u32).to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        Self {
            buf,
            max_bytes: max_bytes.max(24),
            packet_count: 0,
        }
    }

    /// Returns `true` when there is room for another minimum-sized Ethernet capture record.
    pub fn has_capacity(&self) -> bool {
        self.buf.len() + 16 + 64 < self.max_bytes
    }

    /// Appends one captured Ethernet frame timestamped at `rel_us` microseconds from capture start.
    pub fn push_frame(&mut self, rel_us: u64, frame: &[u8]) -> bool {
        let avail = self.max_bytes.saturating_sub(self.buf.len() + 16);
        let cap_len = frame.len().min(avail);
        if cap_len < 14 {
            return false;
        }
        let ts_sec = (rel_us / 1_000_000) as u32;
        let ts_usec = (rel_us % 1_000_000) as u32;
        self.buf.extend_from_slice(&ts_sec.to_le_bytes());
        self.buf.extend_from_slice(&ts_usec.to_le_bytes());
        self.buf.extend_from_slice(&(cap_len as u32).to_le_bytes());
        self.buf
            .extend_from_slice(&(frame.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(&frame[..cap_len]);
        self.packet_count += 1;
        true
    }

    /// Consumes the writer and returns `(pcap_bytes, captured_packet_count)`.
    pub fn finish(self) -> (Vec<u8>, usize) {
        (self.buf, self.packet_count)
    }
}
