#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path packet, HTTP/JSON formatting, diagnostic parsing,
//! and process virtual-memory/frame helpers extracted from `cranos-kernel` (`net.rs` and `process.rs`).

use alloc::string::String;
use alloc::vec::Vec;

use crate::http_wire::{
    ApiNetIrqSummary, ETH_TYPE_IPV4, IP_PROTO_ICMP, IP_PROTO_UDP, MAX_ETH_FRAME, MAX_IPV4_PACKET,
    StackStr, format_ipv4_buf, format_mac_buf, write_json_escaped,
};
use crate::openai_sse::{push_json_escape_strict, push_u64_dec};
use crate::process::BASE;

/// EtherType for Address Resolution Protocol (ARP).
pub const ETH_TYPE_ARP: u16 = 0x0806;
/// EtherType for Wake-on-LAN Layer-2 magic frames.
pub const ETH_TYPE_WOL: u16 = 0x0842;
/// IPv4 protocol number for Transmission Control Protocol (TCP).
pub const IP_PROTO_TCP: u8 = 6;
/// Default IPv4 TCP Maximum Segment Size (bytes).
pub const DEFAULT_TCP_MSS: usize = 1460;
/// Ethernet II + 28-byte IPv4 ARP packet total frame length.
pub const ARP_ETH_FRAME_LEN: usize = 42;
/// Standard 40-byte ICMP Echo Request probe payload length used by kernel `ping`.
pub const PING_ICMP_LEN: usize = 40;
/// Standard 102-byte Wake-on-LAN magic packet length (`6 * 0xFF + 16 * MAC`).
pub const WOL_MAGIC_LEN: usize = 102;

#[inline]
fn fold_checksum(mut sum: u64) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

#[inline]
fn accumulate_ones_complement_u64(data: &[u8]) -> u64 {
    let mut sum = 0u64;
    let (chunks8, rem8) = data.as_chunks::<8>();
    for &c in chunks8 {
        let word = u64::from_be_bytes(c);
        sum += (word >> 32) + (word & 0xFFFF_FFFF);
    }
    let (chunks4, rem4) = rem8.as_chunks::<4>();
    for &c in chunks4 {
        sum += u32::from_be_bytes(c) as u64;
    }
    let mut i = 0usize;
    while i + 1 < rem4.len() {
        sum += u16::from_be_bytes([rem4[i], rem4[i + 1]]) as u64;
        i += 2;
    }
    if i < rem4.len() {
        sum += (rem4[i] as u64) << 8;
    }
    sum
}

/// Computes the RFC 1071 ones-complement Internet checksum over `data` using 64-bit word folding.
#[inline]
pub fn inet_checksum(data: &[u8]) -> u16 {
    fold_checksum(accumulate_ones_complement_u64(data))
}

/// Computes the IPv4 Layer-4 (TCP/UDP) pseudo-header + payload checksum using 64-bit word folding.
#[inline]
pub fn l4_checksum(src: [u8; 4], dst: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let mut sum = u32::from_be_bytes(src) as u64
        + u32::from_be_bytes(dst) as u64
        + proto as u64
        + payload.len() as u64;
    sum += accumulate_ones_complement_u64(payload);
    fold_checksum(sum)
}

/// Encodes an Ethernet II frame into `out`, returning the frame byte length if it fits cleanly.
#[inline]
pub fn build_eth_frame_into(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    eth_type: u16,
    payload: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let len = 14usize.checked_add(payload.len())?;
    if len > MAX_ETH_FRAME || len > out.len() {
        return None;
    }
    out[0..6].copy_from_slice(&dst_mac);
    out[6..12].copy_from_slice(&src_mac);
    out[12..14].copy_from_slice(&eth_type.to_be_bytes());
    out[14..len].copy_from_slice(payload);
    Some(len)
}

/// Specification for a single-pass Ethernet II + IPv4 ARP frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArpFrameSpec {
    pub eth_dst: [u8; 6],
    pub src_mac: [u8; 6],
    pub src_ip: [u8; 4],
    pub target_mac: [u8; 6],
    pub target_ip: [u8; 4],
    pub op: u16,
}

/// Encodes an Ethernet II + 28-byte IPv4 ARP packet directly into a 42-byte stack buffer.
#[inline]
pub fn build_arp_eth_frame_into(spec: ArpFrameSpec, out: &mut [u8; ARP_ETH_FRAME_LEN]) -> usize {
    out[0..6].copy_from_slice(&spec.eth_dst);
    out[6..12].copy_from_slice(&spec.src_mac);
    out[12..14].copy_from_slice(&ETH_TYPE_ARP.to_be_bytes());
    out[14..16].copy_from_slice(&1u16.to_be_bytes()); // Ethernet
    out[16..18].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    out[18] = 6;
    out[19] = 4;
    out[20..22].copy_from_slice(&spec.op.to_be_bytes());
    out[22..28].copy_from_slice(&spec.src_mac);
    out[28..32].copy_from_slice(&spec.src_ip);
    out[32..38].copy_from_slice(&spec.target_mac);
    out[38..42].copy_from_slice(&spec.target_ip);
    ARP_ETH_FRAME_LEN
}

/// Specification for single-pass Ethernet II + IPv4 raw L4 packet assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ipv4RawFrameSpec {
    pub src_mac: [u8; 6],
    pub dst_mac: [u8; 6],
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub ip_id: u16,
    pub proto: u8,
}

/// Assembles an Ethernet II + IPv4 + L4 frame directly into one contiguous buffer (avoiding
/// intermediate L3 copies).
#[inline]
pub fn build_ipv4_raw_eth_frame_into(
    spec: Ipv4RawFrameSpec,
    l4: &[u8],
    out: &mut [u8],
) -> Option<usize> {
    let ip_len = 20usize.checked_add(l4.len())?;
    let frame_len = 14usize.checked_add(ip_len)?;
    if ip_len > MAX_IPV4_PACKET || frame_len > MAX_ETH_FRAME || frame_len > out.len() {
        return None;
    }
    let dst = &mut out[..frame_len];
    dst[0..6].copy_from_slice(&spec.dst_mac);
    dst[6..12].copy_from_slice(&spec.src_mac);
    dst[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    dst[14] = 0x45;
    dst[15] = 0;
    dst[16..18].copy_from_slice(&(ip_len as u16).to_be_bytes());
    dst[18..20].copy_from_slice(&spec.ip_id.to_be_bytes());
    dst[20..22].copy_from_slice(&0x4000u16.to_be_bytes()); // DF
    dst[22] = 64;
    dst[23] = spec.proto;
    dst[24] = 0;
    dst[25] = 0;
    dst[26..30].copy_from_slice(&spec.src_ip);
    dst[30..34].copy_from_slice(&spec.dst_ip);
    let csum = inet_checksum(&dst[14..34]);
    dst[24..26].copy_from_slice(&csum.to_be_bytes());
    dst[34..frame_len].copy_from_slice(l4);
    Some(frame_len)
}

/// Specification for single-pass Ethernet II + IPv4 + TCP frame assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcpEthFrameSpec {
    pub src_mac: [u8; 6],
    pub dst_mac: [u8; 6],
    pub local_ip: [u8; 4],
    pub peer_ip: [u8; 4],
    pub ip_id: u16,
    pub local_port: u16,
    pub peer_port: u16,
    pub seq: u32,
    pub ack: u32,
    pub flags: u8,
}

/// Assembles an Ethernet II + IPv4 + TCP (optional options + payload) frame in a single buffer
/// with zero heap allocations.
pub fn build_tcp_ipv4_eth_frame_into(
    spec: TcpEthFrameSpec,
    opts: &[u8],
    data: &[u8],
    frame: &mut [u8],
) -> Option<usize> {
    if !opts.len().is_multiple_of(4) {
        return None;
    }
    let tcp_hdr_len = 20usize.checked_add(opts.len())?;
    let tcp_len = tcp_hdr_len.checked_add(data.len())?;
    let ip_len = 20usize.checked_add(tcp_len)?;
    let frame_len = 14usize.checked_add(ip_len)?;
    if tcp_hdr_len > 60
        || ip_len > MAX_IPV4_PACKET
        || frame_len > MAX_ETH_FRAME
        || frame_len > frame.len()
    {
        return None;
    }
    let out = &mut frame[..frame_len];
    out[0..6].copy_from_slice(&spec.dst_mac);
    out[6..12].copy_from_slice(&spec.src_mac);
    out[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    out[14] = 0x45;
    out[15] = 0;
    out[16..18].copy_from_slice(&(ip_len as u16).to_be_bytes());
    out[18..20].copy_from_slice(&spec.ip_id.to_be_bytes());
    out[20..22].copy_from_slice(&0x4000u16.to_be_bytes());
    out[22] = 64;
    out[23] = IP_PROTO_TCP;
    out[24] = 0;
    out[25] = 0;
    out[26..30].copy_from_slice(&spec.local_ip);
    out[30..34].copy_from_slice(&spec.peer_ip);
    let ip_csum = inet_checksum(&out[14..34]);
    out[24..26].copy_from_slice(&ip_csum.to_be_bytes());

    let tcp_start = 34;
    out[tcp_start..tcp_start + 2].copy_from_slice(&spec.local_port.to_be_bytes());
    out[tcp_start + 2..tcp_start + 4].copy_from_slice(&spec.peer_port.to_be_bytes());
    out[tcp_start + 4..tcp_start + 8].copy_from_slice(&spec.seq.to_be_bytes());
    out[tcp_start + 8..tcp_start + 12].copy_from_slice(&spec.ack.to_be_bytes());
    out[tcp_start + 12] = ((tcp_hdr_len / 4) as u8) << 4;
    out[tcp_start + 13] = spec.flags;
    out[tcp_start + 14..tcp_start + 16].copy_from_slice(&32768u16.to_be_bytes());
    out[tcp_start + 16] = 0;
    out[tcp_start + 17] = 0;
    out[tcp_start + 18] = 0;
    out[tcp_start + 19] = 0;
    if !opts.is_empty() {
        out[tcp_start + 20..tcp_start + tcp_hdr_len].copy_from_slice(opts);
    }
    if !data.is_empty() {
        out[tcp_start + tcp_hdr_len..frame_len].copy_from_slice(data);
    }
    let tcp_csum = l4_checksum(
        spec.local_ip,
        spec.peer_ip,
        IP_PROTO_TCP,
        &out[tcp_start..frame_len],
    );
    out[tcp_start + 16..tcp_start + 18].copy_from_slice(&tcp_csum.to_be_bytes());
    Some(frame_len)
}

/// Builds a 40-byte ICMP Echo Request probe payload (`ident`, `seq`) into `out`.
#[inline]
pub fn build_icmp_echo_request_into(ident: u16, seq: u16, out: &mut [u8; PING_ICMP_LEN]) -> usize {
    *out = [0u8; PING_ICMP_LEN];
    out[0] = 8; // Echo Request
    out[4..6].copy_from_slice(&ident.to_be_bytes());
    out[6..8].copy_from_slice(&seq.to_be_bytes());
    for (i, slot) in out.iter_mut().enumerate().skip(8) {
        *slot = i as u8;
    }
    let csum = inet_checksum(out);
    out[2..4].copy_from_slice(&csum.to_be_bytes());
    PING_ICMP_LEN
}

/// Encodes a 102-byte Wake-on-LAN magic payload (`6 * 0xFF + 16 * target_mac`) into `out`.
#[inline]
pub fn build_wol_magic_into(target_mac: [u8; 6], out: &mut [u8; WOL_MAGIC_LEN]) -> usize {
    out[0..6].fill(0xFF);
    for i in 0..16 {
        let start = 6 + i * 6;
        out[start..start + 6].copy_from_slice(&target_mac);
    }
    WOL_MAGIC_LEN
}

/// Parsed fields of a 28-byte IPv4/Ethernet ARP payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedArpPacket {
    pub op: u16,
    pub sender_mac: [u8; 6],
    pub sender_ip: [u8; 4],
    pub target_mac: [u8; 6],
    pub target_ip: [u8; 4],
}

/// Parses an ARP payload (`>= 28` bytes after Ethernet II header) fail-closed with zero allocations.
#[inline]
pub fn parse_arp_packet(payload: &[u8]) -> Option<ParsedArpPacket> {
    if payload.len() < 28 {
        return None;
    }
    Some(ParsedArpPacket {
        op: u16::from_be_bytes([payload[6], payload[7]]),
        sender_mac: [
            payload[8],
            payload[9],
            payload[10],
            payload[11],
            payload[12],
            payload[13],
        ],
        sender_ip: [payload[14], payload[15], payload[16], payload[17]],
        target_mac: [
            payload[18],
            payload[19],
            payload[20],
            payload[21],
            payload[22],
            payload[23],
        ],
        target_ip: [payload[24], payload[25], payload[26], payload[27]],
    })
}

/// Parsed IPv4 header slice boundaries and addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedIpv4Header {
    pub ihl: usize,
    pub total_len: usize,
    pub proto: u8,
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
}

/// Parses and bounds-checks an IPv4 packet starting at byte 0 of the IPv4 header.
#[inline]
pub fn parse_ipv4_packet(ip: &[u8]) -> Option<ParsedIpv4Header> {
    if ip.len() < 20 || (ip[0] >> 4) != 4 {
        return None;
    }
    let ihl = ((ip[0] & 0x0F) as usize) * 4;
    if ihl < 20 || ihl > ip.len() {
        return None;
    }
    let total_len = (u16::from_be_bytes([ip[2], ip[3]]) as usize).min(ip.len());
    if total_len < ihl {
        return None;
    }
    Some(ParsedIpv4Header {
        ihl,
        total_len,
        proto: ip[9],
        src_ip: [ip[12], ip[13], ip[14], ip[15]],
        dst_ip: [ip[16], ip[17], ip[18], ip[19]],
    })
}

/// Borrowed parsed TCP-over-IPv4 Ethernet frame view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedTcpSegment<'a> {
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub src_port: u16,
    pub dst_port: u16,
    pub seq: u32,
    pub ack: u32,
    pub flags: u8,
    pub data_offset: usize,
    pub options: &'a [u8],
    pub payload: &'a [u8],
}

/// Parses an Ethernet II + IPv4 + TCP frame fail-closed without allocating.
#[inline]
pub fn parse_tcp_ipv4_frame(frame: &[u8]) -> Option<ParsedTcpSegment<'_>> {
    if frame.len() < 14 + 20 + 20 || u16::from_be_bytes([frame[12], frame[13]]) != ETH_TYPE_IPV4 {
        return None;
    }
    let ip_slice = &frame[14..];
    let ip = parse_ipv4_packet(ip_slice)?;
    if ip.proto != IP_PROTO_TCP || ip.total_len < ip.ihl + 20 {
        return None;
    }
    let tcp = &ip_slice[ip.ihl..ip.total_len];
    let data_offset = ((tcp[12] >> 4) as usize) * 4;
    if data_offset < 20 || data_offset > tcp.len() {
        return None;
    }
    Some(ParsedTcpSegment {
        src_ip: ip.src_ip,
        dst_ip: ip.dst_ip,
        src_port: u16::from_be_bytes([tcp[0], tcp[1]]),
        dst_port: u16::from_be_bytes([tcp[2], tcp[3]]),
        seq: u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]),
        ack: u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]),
        flags: tcp[13],
        data_offset,
        options: &tcp[20..data_offset],
        payload: &tcp[data_offset..],
    })
}

/// Parses the TCP MSS option from a SYN/SYN-ACK options slice, clamped to `[536, default_mss]`.
#[inline]
pub fn parse_tcp_mss_option(options: &[u8], default_mss: usize) -> usize {
    let mut peer_mss = default_mss;
    let mut o = 0usize;
    while o < options.len() {
        match options[o] {
            0 => break,
            1 => o += 1,
            k if o + 1 < options.len() => {
                let ol = options[o + 1] as usize;
                if ol < 2 || o + ol > options.len() {
                    break;
                }
                if k == 2 && ol == 4 {
                    let m = u16::from_be_bytes([options[o + 2], options[o + 3]]) as usize;
                    peer_mss = m.clamp(536, default_mss);
                }
                o += ol;
            }
            _ => break,
        }
    }
    peer_mss
}

/// Borrowed parsed ICMP-over-IPv4 Ethernet frame view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedIcmpSegment<'a> {
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub icmp_type: u8,
    pub code: u8,
    pub ident: u16,
    pub seq: u16,
    pub payload: &'a [u8],
}

/// Parses an Ethernet II + IPv4 + ICMP frame fail-closed without allocating.
#[inline]
pub fn parse_icmp_ipv4_frame(frame: &[u8]) -> Option<ParsedIcmpSegment<'_>> {
    if frame.len() < 14 + 20 + 8 || u16::from_be_bytes([frame[12], frame[13]]) != ETH_TYPE_IPV4 {
        return None;
    }
    let ip_slice = &frame[14..];
    let ip = parse_ipv4_packet(ip_slice)?;
    if ip.proto != IP_PROTO_ICMP || ip.total_len < ip.ihl + 8 {
        return None;
    }
    let icmp = &ip_slice[ip.ihl..ip.total_len];
    Some(ParsedIcmpSegment {
        src_ip: ip.src_ip,
        dst_ip: ip.dst_ip,
        icmp_type: icmp[0],
        code: icmp[1],
        ident: u16::from_be_bytes([icmp[4], icmp[5]]),
        seq: u16::from_be_bytes([icmp[6], icmp[7]]),
        payload: &icmp[8..],
    })
}

/// Parsed fields of a DHCPv4 BOOTREPLY packet (`DHCPOFFER` / `DHCPACK`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DhcpReplySpec {
    pub msg_type: u8,
    pub yiaddr: [u8; 4],
    pub server_ip: [u8; 4],
    pub mask: [u8; 4],
    pub router: [u8; 4],
    pub dns: [u8; 4],
    pub ntp: [u8; 4],
}

/// Parses an Ethernet II + IPv4 + UDP (67 -> 68) + DHCPv4 BOOTREPLY packet matching `xid` and
/// optional client MAC (`chaddr`).
pub fn parse_dhcp_reply_frame(
    frame: &[u8],
    xid: u32,
    expected_mac: Option<[u8; 6]>,
) -> Option<DhcpReplySpec> {
    if frame.len() < 14 + 20 + 8 + 244
        || u16::from_be_bytes([frame[12], frame[13]]) != ETH_TYPE_IPV4
    {
        return None;
    }
    let ip_slice = &frame[14..];
    let ip = parse_ipv4_packet(ip_slice)?;
    if ip.proto != IP_PROTO_UDP || ip.total_len < ip.ihl + 8 + 244 {
        return None;
    }
    let udp = &ip_slice[ip.ihl..ip.total_len];
    let dst_port = u16::from_be_bytes([udp[2], udp[3]]);
    if dst_port != 68 || udp[..2] != 67u16.to_be_bytes() {
        return None;
    }
    let dhcp = &udp[8..];
    if dhcp.len() < 244
        || dhcp[0] != 2
        || u32::from_be_bytes([dhcp[4], dhcp[5], dhcp[6], dhcp[7]]) != xid
    {
        return None;
    }
    if let Some(mac) = expected_mac
        && dhcp[28..34] != mac
    {
        return None;
    }
    if dhcp[236..240] != [99, 130, 83, 99] {
        return None;
    }
    let yiaddr = [dhcp[16], dhcp[17], dhcp[18], dhcp[19]];
    let mut server_ip = [dhcp[20], dhcp[21], dhcp[22], dhcp[23]];
    if server_ip == [0; 4] {
        server_ip = ip.src_ip;
    }
    let mut msg_type = 0u8;
    let mut mask = [255, 255, 255, 0];
    let mut router = [0u8; 4];
    let mut dns = [0u8; 4];
    let mut ntp = [0u8; 4];
    let mut o = 240usize;
    while o < dhcp.len() {
        let code = dhcp[o];
        if code == 255 {
            break;
        }
        if code == 0 {
            o += 1;
            continue;
        }
        if o + 1 >= dhcp.len() {
            break;
        }
        let len = dhcp[o + 1] as usize;
        if o + 2 + len > dhcp.len() {
            break;
        }
        let val = &dhcp[o + 2..o + 2 + len];
        match code {
            53 if len >= 1 => msg_type = val[0],
            1 if len >= 4 => mask.copy_from_slice(&val[0..4]),
            3 if len >= 4 => router.copy_from_slice(&val[0..4]),
            6 if len >= 4 => dns.copy_from_slice(&val[0..4]),
            42 if len >= 4 => ntp.copy_from_slice(&val[0..4]),
            54 if len >= 4 => server_ip.copy_from_slice(&val[0..4]),
            _ => {}
        }
        o += 2 + len;
    }
    Some(DhcpReplySpec {
        msg_type,
        yiaddr,
        server_ip,
        mask,
        router,
        dns,
        ntp,
    })
}

/// Parses a dotted-quad IPv4 address string with zero allocations.
#[inline]
pub fn parse_ipv4_addr(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.trim().split('.');
    let a = parts.next()?.parse::<u8>().ok()?;
    let b = parts.next()?.parse::<u8>().ok()?;
    let c = parts.next()?.parse::<u8>().ok()?;
    let d = parts.next()?.parse::<u8>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a, b, c, d])
}

/// Parses a colon- or dash-separated 6-octet MAC address string with zero allocations.
#[inline]
pub fn parse_mac_addr(s: &str) -> Option<[u8; 6]> {
    let mut mac = [0u8; 6];
    let mut count = 0usize;
    for part in s.trim().split([':', '-']) {
        if count >= 6 || part.is_empty() || part.len() > 2 {
            return None;
        }
        mac[count] = u8::from_str_radix(part, 16).ok()?;
        count += 1;
    }
    if count == 6 { Some(mac) } else { None }
}

/// Parses a UEFI boot entry hex ID (`Boot0003`, `0x0003`, `3`) with zero allocations.
#[inline]
pub fn parse_boot_hex_u16(raw: &str) -> Option<u16> {
    let t = raw
        .trim()
        .trim_start_matches("Boot")
        .trim_start_matches("boot")
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    if t.is_empty() || t.len() > 4 {
        return None;
    }
    u16::from_str_radix(t, 16).ok()
}

/// Extracts an unsigned decimal integer value for `"key": <digits>` directly from JSON text
/// without allocating a pattern or digit string.
#[inline]
pub fn extract_json_uint_ref(body: &str, key: &str) -> Option<usize> {
    let bytes = body.as_bytes();
    let key_bytes = key.as_bytes();
    let needle_len = key_bytes.len().checked_add(2)?;
    if bytes.len() < needle_len {
        return None;
    }
    let mut i = 0usize;
    while i + needle_len <= bytes.len() {
        if bytes[i] == b'"'
            && bytes[i + 1 + key_bytes.len()] == b'"'
            && &bytes[i + 1..i + 1 + key_bytes.len()] == key_bytes
        {
            let tail = &body[i + needle_len..];
            let colon = tail.find(':')?;
            let digits = tail[colon + 1..].trim_start();
            let end = digits
                .as_bytes()
                .iter()
                .position(|b| !b.is_ascii_digit())
                .unwrap_or(digits.len());
            if end == 0 {
                return None;
            }
            return digits[..end].parse::<usize>().ok();
        }
        i += 1;
    }
    None
}

/// Parsed HTTP GET target (`host`, `port`, `path`) borrowed directly from `url_or_host`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpGetTarget<'a> {
    pub host: &'a str,
    pub port: u16,
    pub path: &'a str,
}

/// Parses `http://host:port/path` or `host/path` into borrowed slices without allocating.
#[inline]
pub fn parse_http_get_url(url_or_host: &str) -> HttpGetTarget<'_> {
    let trimmed = url_or_host.trim();
    let stripped = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    let (host_port, path) = match stripped.find('/') {
        Some(i) => (&stripped[..i], &stripped[i..]),
        None => (stripped, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().unwrap_or(80)),
        None => (host_port, 80),
    };
    HttpGetTarget { host, port, path }
}

/// Formats an HTTP/1.1 GET request into caller-supplied byte slice `out` without allocating.
#[inline]
pub fn build_http_get_request_into(path: &str, host: &str, out: &mut [u8]) -> Option<usize> {
    let parts: [&[u8]; 7] = [
        b"GET ",
        path.as_bytes(),
        b" HTTP/1.1\r\nHost: ",
        host.as_bytes(),
        b"\r\nUser-Agent: CranOS/0.9\r\nConnection: close\r\n\r\n",
        b"",
        b"",
    ];
    let mut total = 0usize;
    for p in parts {
        total = total.checked_add(p.len())?;
    }
    if total > out.len() {
        return None;
    }
    let mut pos = 0usize;
    for p in parts {
        if !p.is_empty() {
            out[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
    }
    Some(total)
}

#[inline]
fn push_ip_str(out: &mut String, ip: [u8; 4]) {
    let mut buf = [0u8; 15];
    let n = format_ipv4_buf(ip, &mut buf);
    if let Ok(s) = core::str::from_utf8(&buf[..n]) {
        out.push_str(s);
    }
}

#[inline]
fn push_mac_str(out: &mut String, mac: [u8; 6]) {
    let mut buf = [0u8; 17];
    format_mac_buf(mac, &mut buf);
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_bool_str(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_u64_hex_prefixed(out: &mut String, val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut i = buf.len();
    let mut v = val;
    while v > 0 {
        i -= 1;
        buf[i] = HEX[(v & 0x0F) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u16_hex_prefixed_width(out: &mut String, val: u16, hex_digits: usize) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    let mut digits = [b'0'; 4];
    let mut v = val;
    let mut count = 0usize;
    loop {
        digits[3 - count] = HEX[(v & 0x0F) as usize];
        count += 1;
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    let width = hex_digits.clamp(count, 4);
    let start = 4 - width;
    if let Ok(s) = core::str::from_utf8(&digits[start..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u8_hex_2(out: &mut String, val: u8) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [HEX[(val >> 4) as usize], HEX[(val & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Appends `<prefix><ordinal>` interface name (e.g. `eth0`, `wlan1`) directly into `out`.
#[inline]
pub fn write_iface_name_into(out: &mut String, prefix: &str, ordinal: usize) {
    out.push_str(prefix);
    push_u64_dec(out, ordinal as u64);
}

/// Writes `{"ok":false,"error":"<escaped>"}\n` into `out` in a single pass with zero
/// intermediate allocations.
#[inline]
pub fn write_json_ok_error_into(out: &mut String, err: &str) {
    out.reserve(err.len() + 28);
    out.push_str("{\"ok\":false,\"error\":\"");
    let _ = write_json_escaped(out, err);
    out.push_str("\"}\n");
}

/// Writes `{"ok":false,"error":"<single-quoted>"}\n` replacing `"` with `'` directly into `out`.
#[inline]
pub fn write_json_ok_error_squote_into(out: &mut String, err: &str) {
    out.reserve(err.len() + 24);
    out.push_str("{\"ok\":false,\"error\":\"");
    let bytes = err.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            if i > start {
                out.push_str(&err[start..i]);
            }
            out.push('\'');
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&err[start..]);
    }
    out.push_str("\"}\n");
}

/// Writes `{"error":"<escaped>"}\n` directly into `out` in a single pass.
#[inline]
pub fn write_json_error_into(out: &mut String, err: &str) {
    out.reserve(err.len() + 18);
    out.push_str("{\"error\":\"");
    let _ = write_json_escaped(out, err);
    out.push_str("\"}\n");
}

/// Writes strict RFC 8259 JSON matching `serde_json::json!({"error": err})` or
/// `serde_json::json!({"ok": false, "error": err})` (alphabetical key order).
#[inline]
pub fn write_serde_error_json_into(
    out: &mut String,
    ok_false: bool,
    err: &str,
    trailing_newline: bool,
) {
    out.reserve(err.len() + 28);
    out.push_str("{\"error\":\"");
    push_json_escape_strict(out, err);
    if ok_false {
        out.push_str("\",\"ok\":false}");
    } else {
        out.push_str("\"}");
    }
    if trailing_newline {
        out.push('\n');
    }
}

/// Streams the `/api/net` prefix up to and including `\"interfaces\":` using stack integer formatting.
#[inline]
pub fn write_api_net_prefix_into(out: &mut String, summary: &ApiNetIrqSummary) {
    out.push_str("{\"irq_mode\":\"");
    out.push_str(summary.mode.as_str());
    out.push_str("\",\"irq_vector\":");
    push_u64_dec(out, u64::from(summary.vector));
    out.push_str(",\"rx_irqs\":");
    push_u64_dec(out, summary.rx_irqs);
    out.push_str(",\"irq_arms\":");
    push_u64_dec(out, summary.arms);
    out.push_str(",\"irq_wakes\":");
    push_u64_dec(out, summary.wakes);
    out.push_str(",\"irq_races_caught\":");
    push_u64_dec(out, summary.races_caught);
    out.push_str(",\"wifi_irq_mode\":\"");
    out.push_str(summary.wifi_mode.as_str());
    out.push_str("\",\"wifi_irq_vector\":");
    push_u64_dec(out, u64::from(summary.wifi_vector));
    out.push_str(",\"wifi_rx_irqs\":");
    push_u64_dec(out, summary.wifi_rx_irqs);
    out.push_str(",\"wifi_irq_arms\":");
    push_u64_dec(out, summary.wifi_arms);
    out.push_str(",\"wifi_irq_wakes\":");
    push_u64_dec(out, summary.wifi_wakes);
    out.push_str(",\"wifi_irq_races_caught\":");
    push_u64_dec(out, summary.wifi_races_caught);
    out.push_str(",\"interfaces\":");
}

/// Appends one entry of the `/models` JSON array into `out` without temporary allocations.
#[inline]
pub fn write_model_row_json_into(
    out: &mut String,
    index: usize,
    title: &str,
    filename: &str,
    path: &str,
    arch: &str,
    size_mib: u64,
) {
    if index > 0 {
        out.push(',');
    }
    out.push_str("{\"index\":");
    push_u64_dec(out, index as u64);
    out.push_str(",\"title\":\"");
    let _ = write_json_escaped(out, title);
    out.push_str("\",\"filename\":\"");
    let _ = write_json_escaped(out, filename);
    out.push_str("\",\"path\":\"");
    let _ = write_json_escaped(out, path);
    out.push_str("\",\"arch\":\"");
    let _ = write_json_escaped(out, arch);
    out.push_str("\",\"size_mib\":");
    push_u64_dec(out, size_mib);
    out.push('}');
}

/// Streams `{"path":"<esc>","entries":[` header for `/ntfs/list` and `/esp/list`.
#[inline]
pub fn write_dir_list_header_into(out: &mut String, path: &str) {
    out.push_str("{\"path\":\"");
    let _ = write_json_escaped(out, path);
    out.push_str("\",\"entries\":[");
}

/// Streams one entry object for `/ntfs/list` and `/esp/list` into `out` without allocations.
#[inline]
pub fn write_dir_list_entry_into(
    out: &mut String,
    emitted_index: usize,
    name: &str,
    is_dir: bool,
    size: u64,
) {
    if emitted_index > 0 {
        out.push(',');
    }
    out.push_str("{\"name\":\"");
    let _ = write_json_escaped(out, name);
    out.push_str("\",\"is_dir\":");
    push_bool_str(out, is_dir);
    out.push_str(",\"size\":");
    push_u64_dec(out, size);
    out.push('}');
}

/// Writes `/fs` extra response headers (`X-File-Size`, `X-Range-Offset`) into a stack buffer.
#[inline]
pub fn write_fs_range_headers_into(out: &mut StackStr<96>, total: u64, offset: u64) {
    use core::fmt::Write as _;
    let _ = write!(out, "X-File-Size: {total}\r\nX-Range-Offset: {offset}\r\n");
}

/// Writes `/disk/raw` extra response headers (`X-Disk-Sectors`, `X-Sector-Size`) into a stack buffer.
#[inline]
pub fn write_disk_raw_headers_into(out: &mut StackStr<96>, total_sectors: u64, sector_size: u32) {
    use core::fmt::Write as _;
    let _ = write!(
        out,
        "X-Disk-Sectors: {total_sectors}\r\nX-Sector-Size: {sector_size}\r\n"
    );
}

/// Streams one `/vr/games` object with strict RFC 8259 escaping and alphabetical keys.
#[inline]
pub fn write_vr_game_entry_json_into(
    out: &mut String,
    index: usize,
    app_id: &str,
    exe_rel: &str,
    install_dir: &str,
    library_root: &str,
    name: &str,
) {
    if index > 0 {
        out.push(',');
    }
    out.push_str("{\"app_id\":\"");
    push_json_escape_strict(out, app_id);
    out.push_str("\",\"exe\":\"");
    push_json_escape_strict(out, exe_rel);
    out.push_str("\",\"install_dir\":\"");
    push_json_escape_strict(out, install_dir);
    out.push_str("\",\"library_root\":\"");
    push_json_escape_strict(out, library_root);
    out.push_str("\",\"name\":\"");
    push_json_escape_strict(out, name);
    out.push_str("\"}");
}

/// Appends the formatted one-line raw packet summary matching `sniff_wire` directly into `out`.
pub fn write_sniff_frame_desc_into(out: &mut String, frame: &[u8]) {
    if frame.len() < 14 {
        return;
    }
    let et = u16::from_be_bytes([frame[12], frame[13]]);
    if et == ETH_TYPE_ARP && frame.len() >= 42 {
        let op = u16::from_be_bytes([frame[20], frame[21]]);
        out.push_str("ARP ");
        out.push_str(if op == 1 { "WHO-HAS " } else { "REPLY " });
        push_ip_str(out, [frame[28], frame[29], frame[30], frame[31]]);
        out.push_str(" -> ");
        push_ip_str(out, [frame[38], frame[39], frame[40], frame[41]]);
        return;
    }
    if et == ETH_TYPE_IPV4 && frame.len() >= 34 {
        let ip = &frame[14..];
        let ihl = ((ip[0] & 0x0F) as usize) * 4;
        let proto = ip[9];
        let src = [ip[12], ip[13], ip[14], ip[15]];
        let dst = [ip[16], ip[17], ip[18], ip[19]];
        let n = frame.len() as u64;
        if proto == IP_PROTO_TCP && ihl >= 20 && ip.len() >= ihl + 20 {
            let sp = u16::from_be_bytes([ip[ihl], ip[ihl + 1]]);
            let dp = u16::from_be_bytes([ip[ihl + 2], ip[ihl + 3]]);
            let fl = ip[ihl + 13];
            out.push_str("TCP ");
            push_ip_str(out, src);
            out.push(':');
            push_u64_dec(out, u64::from(sp));
            out.push_str(" -> ");
            push_ip_str(out, dst);
            out.push(':');
            push_u64_dec(out, u64::from(dp));
            out.push_str(" fl=");
            push_u16_hex_prefixed_width(out, u16::from(fl), 2);
            out.push_str(" (");
            push_u64_dec(out, n);
            out.push_str("B)");
            return;
        }
        if proto == IP_PROTO_UDP && ihl >= 20 && ip.len() >= ihl + 8 {
            let sp = u16::from_be_bytes([ip[ihl], ip[ihl + 1]]);
            let dp = u16::from_be_bytes([ip[ihl + 2], ip[ihl + 3]]);
            out.push_str("UDP ");
            push_ip_str(out, src);
            out.push(':');
            push_u64_dec(out, u64::from(sp));
            out.push_str(" -> ");
            push_ip_str(out, dst);
            out.push(':');
            push_u64_dec(out, u64::from(dp));
            out.push_str(" (");
            push_u64_dec(out, n);
            out.push_str("B)");
            return;
        }
        if proto == IP_PROTO_ICMP && ihl >= 20 && ip.len() >= ihl + 4 {
            out.push_str("ICMP ");
            push_ip_str(out, src);
            out.push_str(" -> ");
            push_ip_str(out, dst);
            out.push_str(" type=");
            push_u64_dec(out, u64::from(ip[ihl]));
            out.push_str(" (");
            push_u64_dec(out, n);
            out.push_str("B)");
            return;
        }
        out.push_str("IPv4 proto=");
        push_u64_dec(out, u64::from(proto));
        out.push(' ');
        push_ip_str(out, src);
        out.push_str(" -> ");
        push_ip_str(out, dst);
        out.push_str(" (");
        push_u64_dec(out, n);
        out.push_str("B)");
        return;
    }
    out.push_str("ETH type=");
    push_u16_hex_prefixed_width(out, et, 4);
    out.push_str(" (");
    push_u64_dec(out, frame.len() as u64);
    out.push_str("B)");
}

/// Appends one `arp_scan_lan` host output line (`  {:15}  {}{}\n`) without allocating.
#[inline]
pub fn write_arp_scan_line_into(out: &mut String, ip: [u8; 4], mac: [u8; 6], is_gateway: bool) {
    let mut ip_buf = [0u8; 15];
    let n = format_ipv4_buf(ip, &mut ip_buf);
    out.push_str("  ");
    if let Ok(s) = core::str::from_utf8(&ip_buf[..n]) {
        out.push_str(s);
    }
    for _ in n..15 {
        out.push(' ');
    }
    out.push_str("  ");
    push_mac_str(out, mac);
    if is_gateway {
        out.push_str(" [GATEWAY]");
    }
    out.push('\n');
}

/// Appends one `detect_dhcp_servers` summary line directly into `out` without allocating.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn write_dhcp_audit_line_into(
    out: &mut String,
    zero_based_index: usize,
    kind: &str,
    server_ip: [u8; 4],
    server_mac: [u8; 6],
    offered_ip: [u8; 4],
    router_ip: [u8; 4],
    dns_ip: [u8; 4],
) {
    out.push_str("  #");
    push_u64_dec(out, (zero_based_index + 1) as u64);
    out.push_str(": [");
    out.push_str(kind);
    out.push_str("] server=");
    push_ip_str(out, server_ip);
    out.push_str(" mac=");
    push_mac_str(out, server_mac);
    out.push_str(" offered=");
    push_ip_str(out, offered_ip);
    out.push_str(" router=");
    push_ip_str(out, router_ip);
    out.push_str(" dns=");
    push_ip_str(out, dns_ip);
    out.push('\n');
}

/// Appends the `send_wol` status summary string directly into `out`.
#[inline]
pub fn write_wol_status_into(out: &mut String, mac: [u8; 6], l2_ok: bool, udp_ok: bool) {
    out.push_str("WoL magic packet sent to ");
    push_mac_str(out, mac);
    out.push_str(" (L2 0x0842=");
    push_bool_str(out, l2_ok);
    out.push_str(", UDP :9=");
    push_bool_str(out, udp_ok);
    out.push(')');
}

/// Borrowed descriptor for one interface block in `net::info_report`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NicInfoBlock<'a> {
    pub name: &'a str,
    pub driver: &'a str,
    pub kind: &'a str,
    pub pci: (u8, u8, u8),
    pub vendor: u16,
    pub device: u16,
    pub mmio_base: u64,
    pub mac: [u8; 6],
    pub link_up: bool,
    pub speed_mbps: u32,
    pub full_duplex: bool,
    pub ip: [u8; 4],
    pub mask: [u8; 4],
    pub gw: [u8; 4],
    pub dns: [u8; 4],
    pub tx: u64,
    pub rx: u64,
    pub arp_cache_len: usize,
}

/// Streams one interface section of `net::info_report` directly into `out` without temporary allocations.
pub fn write_nic_info_block_into(out: &mut String, info: &NicInfoBlock<'_>) {
    out.push_str("NIC ");
    out.push_str(info.name);
    out.push_str(": ");
    out.push_str(info.driver);
    out.push_str(" [");
    out.push_str(info.kind);
    out.push_str("] (");
    push_u8_hex_2(out, info.pci.0);
    out.push(':');
    push_u8_hex_2(out, info.pci.1);
    out.push('.');
    push_u64_dec(out, u64::from(info.pci.2));
    out.push(' ');
    for shift in [12u32, 8, 4, 0] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push(HEX[((info.vendor >> shift) & 0x0F) as usize] as char);
    }
    out.push(':');
    for shift in [12u32, 8, 4, 0] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push(HEX[((info.device >> shift) & 0x0F) as usize] as char);
    }
    out.push_str(") MMIO=");
    push_u64_hex_prefixed(out, info.mmio_base);
    out.push_str("\nMAC: ");
    push_mac_str(out, info.mac);
    out.push_str(" | Link: ");
    out.push_str(if info.link_up { "UP" } else { "DOWN" });
    out.push_str(" (");
    push_u64_dec(out, u64::from(info.speed_mbps));
    out.push_str(" Mbps ");
    out.push_str(if info.full_duplex { "FD" } else { "HD" });
    out.push_str(")\nIPv4: ");
    push_ip_str(out, info.ip);
    out.push_str(" | Mask: ");
    push_ip_str(out, info.mask);
    out.push_str(" | Gateway: ");
    push_ip_str(out, info.gw);
    out.push_str(" | DNS: ");
    push_ip_str(out, info.dns);
    out.push_str("\nCounters: TX=");
    push_u64_dec(out, info.tx);
    out.push_str(" RX=");
    push_u64_dec(out, info.rx);
    out.push_str(" ARP_cache=");
    push_u64_dec(out, info.arp_cache_len as u64);
}

/// Resolved 4-level x86-64 application page-table indices relative to [`BASE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PteIndices {
    pub pdpt_idx: usize,
    pub pd_idx: usize,
    pub pt_idx: usize,
}

/// Computes `(pdpt_idx, pd_idx, pt_idx)` for virtual address `va` inside the 512 GiB user
/// application region rooted at [`BASE`], returning `None` if outside.
#[inline]
pub const fn compute_pte_indices(va: u64) -> Option<PteIndices> {
    let Some(rel) = va.checked_sub(BASE) else {
        return None;
    };
    let pdpt_idx = (rel >> 30) as usize;
    if pdpt_idx >= 512 {
        return None;
    }
    let pd_idx = ((rel >> 21) & 511) as usize;
    let pt_idx = ((rel >> 12) & 511) as usize;
    Some(PteIndices {
        pdpt_idx,
        pd_idx,
        pt_idx,
    })
}

/// Validates page alignment, non-zero byte length, aligned rounding, and `u64` endpoint safety
/// for [`cranos_kernel::process::Space::map_inner`], returning the page-aligned byte length.
#[inline]
pub const fn validate_map_range(va: u64, len: usize, page_size: usize) -> Option<usize> {
    if page_size == 0
        || !page_size.is_power_of_two()
        || len == 0
        || !va.is_multiple_of(page_size as u64)
    {
        return None;
    }
    let Some(aligned) = len.checked_next_multiple_of(page_size) else {
        return None;
    };
    if aligned > isize::MAX as usize {
        return None;
    }
    let last_off = (aligned - page_size) as u64;
    if va.checked_add(last_off).is_none() {
        return None;
    }
    Some(aligned)
}

/// Validates a dynamic page-allocation request against `memory_limit`, returning total byte length.
#[inline]
pub const fn check_dynamic_map_budget(
    used_bytes: usize,
    pages: usize,
    page_size: usize,
    memory_limit: usize,
) -> Result<usize, &'static str> {
    let Some(len) = pages.checked_mul(page_size) else {
        return Err("invalid page count");
    };
    if len == 0 {
        return Err("invalid page count");
    }
    if used_bytes.saturating_add(len) > memory_limit {
        return Err("process memory limit exceeded");
    }
    Ok(len)
}

/// Lightweight mapped user region metadata for host-verified bounds and permission checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessRegionDesc {
    pub va: u64,
    pub len: usize,
    pub writable: bool,
}

/// Returns the first region index in `regions` covering `addr` (optionally requiring `writable`).
#[inline]
pub fn find_covering_region_index(
    regions: &[ProcessRegionDesc],
    addr: u64,
    require_writable: bool,
) -> Option<usize> {
    for (idx, r) in regions.iter().enumerate() {
        if (!require_writable || r.writable)
            && addr >= r.va
            && addr < r.va.saturating_add(r.len as u64)
        {
            return Some(idx);
        }
    }
    None
}

/// Checks whether `[va, va + len)` is completely covered by mapped regions (spanning adjacent
/// mappings when contiguous) without allocating.
#[inline]
pub fn user_range_covered(
    regions: &[ProcessRegionDesc],
    va: u64,
    len: usize,
    require_writable: bool,
) -> bool {
    user_range_covered_with(va, len, |cur| {
        let idx = find_covering_region_index(regions, cur, require_writable)?;
        let r = regions[idx];
        Some((r.va, r.len))
    })
}

/// Checks range coverage across mapped user spans using a caller-supplied region lookup closure,
/// avoiding intermediate `Vec<ProcessRegionDesc>` copies in the kernel.
#[inline]
pub fn user_range_covered_with<F>(va: u64, len: usize, mut lookup: F) -> bool
where
    F: FnMut(u64) -> Option<(u64, usize)>,
{
    if len == 0 {
        return true;
    }
    let Some(end) = va.checked_add(len as u64) else {
        return false;
    };
    let mut cur = va;
    while cur < end {
        let Some((r_va, r_len)) = lookup(cur) else {
            return false;
        };
        let r_end = r_va.saturating_add(r_len as u64);
        if cur < r_va || cur >= r_end {
            return false;
        }
        let take = (r_end - cur).min(end - cur);
        if take == 0 {
            return false;
        }
        cur += take;
    }
    true
}

/// Copies a rendered process exchange slice into caller-reused `out` with zero reallocation when
/// `out.capacity() >= src.len()`.
#[inline]
pub fn copy_frame_slice_into(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(src);
}

/// Writes `"user fault <vector> at <rip:#x>"` directly into `out` without `format!` machinery.
#[inline]
pub fn write_user_fault_error_into(out: &mut String, vector: u64, rip: u64) {
    out.push_str("user fault ");
    push_u64_dec(out, vector);
    out.push_str(" at ");
    push_u64_hex_prefixed(out, rip);
}

/// Writes `"user fault 64 at <rip:#x> yields=<yields> charged_ns=<charged_ns> longest_ns=<longest_ns>"`
/// directly into `out` without `format!` machinery.
#[inline]
pub fn write_budget_fault_error_into(
    out: &mut String,
    rip: u64,
    yields: u64,
    charged_ns: u64,
    longest_ns: u64,
) {
    out.push_str("user fault 64 at ");
    push_u64_hex_prefixed(out, rip);
    out.push_str(" yields=");
    push_u64_dec(out, yields);
    out.push_str(" charged_ns=");
    push_u64_dec(out, charged_ns);
    out.push_str(" longest_ns=");
    push_u64_dec(out, longest_ns);
}
