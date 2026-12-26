//! Pure-safe, zero-allocation hot-path wire formatters, HTTP/query parsers, L2/L3/L4 frame
//! builders, and TLS 1.3 record/signature helpers shared by `cranos-kernel` (`net.rs`, `tls.rs`)
//! and host verification suites.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write};

use crate::net_irq::{IrqMode, NicIrqStats};

/// Standard IEEE 802.3 Ethernet II maximum frame size without FCS.
pub const MAX_ETH_FRAME: usize = 1518;
/// Standard IPv4 MTU.
pub const MAX_IPV4_PACKET: usize = 1500;
/// Maximum ICMP payload size fitting in a single unfragmented IPv4 packet.
pub const MAX_ICMP_PAYLOAD: usize = MAX_IPV4_PACKET - 20;
/// Maximum UDP payload size fitting in a single unfragmented IPv4 packet.
pub const MAX_UDP_PAYLOAD: usize = MAX_IPV4_PACKET - 28;
/// Ethernet type for IPv4.
pub const ETH_TYPE_IPV4: u16 = 0x0800;
/// IPv4 protocol number for ICMP.
pub const IP_PROTO_ICMP: u8 = 1;
/// IPv4 protocol number for UDP.
pub const IP_PROTO_UDP: u8 = 17;

/// TLS 1.3 `CertificateVerify` context string from RFC 8446 §4.4.3.
pub const TLS13_SERVER_CERT_VERIFY_CTX: &[u8] = b"TLS 1.3, server CertificateVerify";
/// Maximum RFC 8446 §4.4.3 `CertificateVerify` message size (64 spaces + 33 ctx + 1 NUL + 64 hash).
pub const TLS13_VERIFY_MSG_MAX: usize = 64 + 33 + 1 + 64;
/// TLS record header length in bytes.
pub const TLS_RECORD_HEADER_LEN: usize = 5;
/// Maximum TLS 1.3 ciphertext record payload length per RFC 8446 §5.2 (`2^14 + 256`).
pub const TLS13_MAX_CIPHERTEXT_LEN: usize = 16_384 + 256;
/// Maximum TLS plaintext fragment length per RFC 8446 §5.1 (`2^14`).
pub const TLS_MAX_PLAINTEXT_LEN: usize = 16_384;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Zero-allocation `core::fmt::Write` sink backed by a caller-owned `Vec<u8>`.
pub struct VecByteWriter<'a>(pub &'a mut Vec<u8>);

impl fmt::Write for VecByteWriter<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Zero-allocation fixed-capacity UTF-8 stack buffer implementing `core::fmt::Write`.
pub struct StackStr<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for StackStr<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackStr<N> {
    /// Creates an empty stack buffer.
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    /// Returns the written UTF-8 slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        // Every write goes through `fmt::Write::write_str`, preserving UTF-8.
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    /// Returns the written raw byte slice.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Returns the current byte length.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const N: usize> fmt::Write for StackStr<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
        if end > N {
            return Err(fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

/// Writes an IPv4 address (`a.b.c.d`) directly into `out` without allocating.
#[inline]
pub fn write_ipv4<W: fmt::Write>(out: &mut W, ip: [u8; 4]) -> fmt::Result {
    let mut buf = [0u8; 15];
    let n = format_ipv4_buf(ip, &mut buf);
    let s = core::str::from_utf8(&buf[..n]).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

/// Formats an IPv4 address into a caller-provided 15-byte buffer, returning the byte count.
#[inline]
pub fn format_ipv4_buf(ip: [u8; 4], out: &mut [u8; 15]) -> usize {
    let mut pos = 0usize;
    for (idx, &octet) in ip.iter().enumerate() {
        if idx > 0 {
            out[pos] = b'.';
            pos += 1;
        }
        pos += write_u8_dec(octet, &mut out[pos..]);
    }
    pos
}

/// Writes a lowercase colon-separated MAC address (`aa:bb:cc:dd:ee:ff`) without allocating.
#[inline]
pub fn write_mac<W: fmt::Write>(out: &mut W, mac: [u8; 6]) -> fmt::Result {
    let mut buf = [0u8; 17];
    format_mac_buf(mac, &mut buf);
    let s = core::str::from_utf8(&buf).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

/// Formats a lowercase colon-separated MAC address into a 17-byte stack buffer.
#[inline]
pub fn format_mac_buf(mac: [u8; 6], out: &mut [u8; 17]) {
    let mut pos = 0usize;
    for (idx, &b) in mac.iter().enumerate() {
        if idx > 0 {
            out[pos] = b':';
            pos += 1;
        }
        out[pos] = HEX_LOWER[(b >> 4) as usize];
        out[pos + 1] = HEX_LOWER[(b & 0x0F) as usize];
        pos += 2;
    }
}

/// Streams a JSON-escaped string directly into `out` without heap allocation, batching clean spans
/// and matching `net.rs::json_escape` byte-for-byte (`\r` stripped, control bytes `< 0x20` -> `' '`).
#[inline]
pub fn write_json_escaped<W: fmt::Write>(out: &mut W, s: &str) -> fmt::Result {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x20 && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }
        if i > start {
            out.write_str(&s[start..i])?;
        }
        match b {
            b'"' => out.write_str("\\\"")?,
            b'\\' => out.write_str("\\\\")?,
            b'\n' => out.write_str("\\n")?,
            b'\r' => {}
            b'\t' => out.write_str("\\t")?,
            _ => out.write_str(" ")?,
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.write_str(&s[start..])?;
    }
    Ok(())
}

/// Borrowed per-interface row used to stream `/health` and `/api/net` `interfaces` JSON with zero
/// intermediate allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterfaceJsonRow<'a> {
    pub id: u16,
    pub name: &'a str,
    pub kind: &'a str,
    pub driver: &'a str,
    pub link_up: bool,
    pub speed_mbps: u32,
    pub ip: [u8; 4],
    pub mask: [u8; 4],
    pub gw: [u8; 4],
    pub dns: [u8; 4],
    pub mac: [u8; 6],
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub irq: NicIrqStats,
}

/// Computes an interface's hardware-attributed `rx_irqs` count from its own MSI wake telemetry.
#[inline]
pub const fn interface_attributed_rx_irqs(irq: NicIrqStats) -> u64 {
    match irq.mode {
        IrqMode::Msi => irq.wakes,
        IrqMode::None => 0,
    }
}

/// Streams a single JSON object for `row` into `out` without intermediate heap allocations.
pub fn write_interface_json<W: fmt::Write>(out: &mut W, row: &InterfaceJsonRow<'_>) -> fmt::Result {
    let rx_irqs = interface_attributed_rx_irqs(row.irq);
    write!(out, "{{\"id\":{},\"name\":\"", row.id)?;
    write_json_escaped(out, row.name)?;
    write!(out, "\",\"kind\":\"{}\",\"driver\":\"", row.kind)?;
    write_json_escaped(out, row.driver)?;
    write!(
        out,
        "\",\"link_up\":{},\"speed_mbps\":{},\"ip\":\"",
        row.link_up, row.speed_mbps
    )?;
    write_ipv4(out, row.ip)?;
    out.write_str("\",\"mask\":\"")?;
    write_ipv4(out, row.mask)?;
    out.write_str("\",\"gw\":\"")?;
    write_ipv4(out, row.gw)?;
    out.write_str("\",\"dns\":\"")?;
    write_ipv4(out, row.dns)?;
    out.write_str("\",\"mac\":\"")?;
    write_mac(out, row.mac)?;
    write!(
        out,
        "\",\"tx_packets\":{},\"rx_packets\":{},\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{}}}",
        row.tx_packets,
        row.rx_packets,
        row.irq.mode.as_str(),
        row.irq.vector,
        rx_irqs,
        row.irq.arms,
        row.irq.wakes,
    )
}

/// Streams the full JSON array of `rows` directly into `out`.
pub fn write_interfaces_json<W: fmt::Write>(
    out: &mut W,
    rows: &[InterfaceJsonRow<'_>],
) -> fmt::Result {
    out.write_char('[')?;
    for (idx, row) in rows.iter().enumerate() {
        if idx > 0 {
            out.write_char(',')?;
        }
        write_interface_json(out, row)?;
    }
    out.write_char(']')
}

/// Aggregate top-level `/api/net` IRQ telemetry computed across all registered interfaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApiNetIrqSummary {
    pub mode: IrqMode,
    pub vector: u8,
    pub rx_irqs: u64,
    pub arms: u64,
    pub wakes: u64,
    pub races_caught: u64,
    pub wifi_mode: IrqMode,
    pub wifi_vector: u8,
    pub wifi_rx_irqs: u64,
    pub wifi_arms: u64,
    pub wifi_wakes: u64,
    pub wifi_races_caught: u64,
}

impl ApiNetIrqSummary {
    /// Accumulates one interface's MSI telemetry into the top-level `/api/net` summary.
    #[inline]
    pub fn record_interface(&mut self, is_wifi: bool, st: NicIrqStats) {
        if st.mode == IrqMode::Msi {
            self.mode = IrqMode::Msi;
            self.vector = st.vector;
        }
        self.arms = self.arms.saturating_add(st.arms);
        self.wakes = self.wakes.saturating_add(st.wakes);
        self.races_caught = self.races_caught.saturating_add(st.races_caught);
        if is_wifi {
            if st.mode == IrqMode::Msi {
                self.wifi_mode = IrqMode::Msi;
                self.wifi_vector = st.vector;
            }
            self.wifi_arms = self.wifi_arms.saturating_add(st.arms);
            self.wifi_wakes = self.wifi_wakes.saturating_add(st.wakes);
            self.wifi_races_caught = self.wifi_races_caught.saturating_add(st.races_caught);
        }
        self.rx_irqs = if self.mode == IrqMode::Msi {
            self.wakes
        } else {
            0
        };
        self.wifi_rx_irqs = if self.wifi_mode == IrqMode::Msi {
            self.wifi_wakes
        } else {
            0
        };
    }
}

/// Streams the full `/api/net` JSON response (including trailing `\n`) directly into `out`.
pub fn write_api_net_json<W: fmt::Write>(
    out: &mut W,
    summary: &ApiNetIrqSummary,
    rows: &[InterfaceJsonRow<'_>],
) -> fmt::Result {
    write!(
        out,
        "{{\"irq_mode\":\"{}\",\"irq_vector\":{},\"rx_irqs\":{},\"irq_arms\":{},\"irq_wakes\":{},\"irq_races_caught\":{},\"wifi_irq_mode\":\"{}\",\"wifi_irq_vector\":{},\"wifi_rx_irqs\":{},\"wifi_irq_arms\":{},\"wifi_irq_wakes\":{},\"wifi_irq_races_caught\":{},\"interfaces\":",
        summary.mode.as_str(),
        summary.vector,
        summary.rx_irqs,
        summary.arms,
        summary.wakes,
        summary.races_caught,
        summary.wifi_mode.as_str(),
        summary.wifi_vector,
        summary.wifi_rx_irqs,
        summary.wifi_arms,
        summary.wifi_wakes,
        summary.wifi_races_caught,
    )?;
    write_interfaces_json(out, rows)?;
    out.write_str("}\n")
}

/// Appends an HTTP/1.1 response header block directly into `out` with zero intermediate allocations,
/// matching `net.rs::send_api_http_bytes_extra` byte-for-byte.
pub fn append_http_response_head(
    out: &mut Vec<u8>,
    status: &str,
    content_type: &str,
    extra_hdrs: &str,
    body_len: usize,
    keep_alive: bool,
) {
    let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
    let est = 240 + status.len() + content_type.len() + extra_hdrs.len();
    out.reserve(est + body_len);
    let mut w = VecByteWriter(out);
    let _ = write!(
        w,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {body_len}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nCache-Control: no-store\r\n{extra_hdrs}Connection: {conn_hdr}\r\n\r\n"
    );
}

/// Appends one HTTP/1.1 chunked-transfer frame (`<hex>\r\n<data>\r\n`) directly into `out` without
/// allocating a temporary hex prefix string.
#[inline]
pub fn append_chunked_frame(out: &mut Vec<u8>, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let mut prefix = [0u8; 18];
    let n = format_usize_hex_crlf(data.len(), &mut prefix);
    out.reserve(n + data.len() + 2);
    out.extend_from_slice(&prefix[..n]);
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
}

/// Looks up the raw (undecoded) value of query parameter `key` in `path` without allocating.
#[inline]
pub fn query_param_raw<'a>(path: &'a str, key: &str) -> Option<&'a str> {
    let (_, query) = path.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

/// URL-decodes `raw`, borrowing directly with zero heap allocations when no `%` or `+` is present.
pub fn url_decode_cow(raw: &str) -> Cow<'_, str> {
    let b = raw.as_bytes();
    if !b.iter().any(|&c| c == b'%' || c == b'+') {
        return Cow::Borrowed(raw);
    }
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(b[i + 1]), hex_nibble(b[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if b[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(b[i]);
        }
        i += 1;
    }
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

/// Looks up and URL-decodes query parameter `key` in `path`, allocating only when percent-encoded.
#[inline]
pub fn query_param_cow<'a>(path: &'a str, key: &str) -> Option<Cow<'a, str>> {
    query_param_raw(path, key).map(url_decode_cow)
}

/// Parses an HTTP request line (`METHOD TARGET ...`) returning `(method, path, path_base)`.
#[inline]
pub fn parse_http_request_line(hdr_part: &str) -> (&str, &str, &str) {
    let first_line = hdr_part.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("/");
    let path_base = path.split('?').next().unwrap_or(path);
    (method, path, path_base)
}

/// Verifies HTTP Bearer authentication (`Authorization: Bearer <token>` header or `?token=...`
/// query parameter) with zero heap allocations in the unescaped fast path.
pub fn check_bearer_auth(req_headers: &str, path: &str, auth_token: &str) -> bool {
    if auth_token.is_empty() {
        return true;
    }
    for line in req_headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("authorization")
        {
            let v = v.trim();
            if let Some(tok) = v
                .strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
                && tok.trim() == auth_token
            {
                return true;
            }
        }
    }
    if let Some(tok) = query_param_cow(path, "token")
        && tok.as_ref() == auth_token
    {
        return true;
    }
    false
}

/// Extracts the raw JSON object substring for `"key": { ... }` from `body` without allocating.
pub fn extract_json_object_field_ref<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let bytes = body.as_bytes();
    let key_bytes = key.as_bytes();
    let needle_len = key_bytes.len().checked_add(2)?;
    if bytes.len() < needle_len {
        return None;
    }
    let mut pos = None;
    let mut i = 0usize;
    while i + needle_len <= bytes.len() {
        if bytes[i] == b'"'
            && bytes[i + 1 + key_bytes.len()] == b'"'
            && &bytes[i + 1..i + 1 + key_bytes.len()] == key_bytes
        {
            pos = Some(i);
            break;
        }
        i += 1;
    }
    let start = pos?;
    let tail = &body[start + needle_len..];
    let colon = tail.find(':')?;
    let rest = tail[colon + 1..].trim_start();
    if !rest.starts_with('{') {
        return None;
    }
    let rbytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (idx, &b) in rbytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&rest[..=idx]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Computes the RFC 1071 ones-complement Internet checksum over `data`.
#[inline]
pub fn inet_checksum(data: &[u8]) -> u16 {
    fold_checksum(accumulate_ones_complement(data))
}

/// Computes the IPv4 Layer-4 (TCP/UDP) pseudo-header + payload checksum.
#[inline]
pub fn l4_checksum(src: [u8; 4], dst: [u8; 4], proto: u8, payload: &[u8]) -> u16 {
    let mut sum = u32::from_be_bytes(src) as u64
        + u32::from_be_bytes(dst) as u64
        + proto as u64
        + payload.len() as u64;
    sum += accumulate_ones_complement(payload);
    fold_checksum(sum)
}

/// Builds an ICMP Echo Reply payload in-place inside `out` from an Echo Request (`type=8, code=0`)
/// without heap allocation. Returns the reply byte length or `None` if malformed / oversized.
pub fn build_icmp_echo_reply_into(request_l4: &[u8], out: &mut [u8]) -> Option<usize> {
    if request_l4.len() < 8
        || request_l4.len() > MAX_ICMP_PAYLOAD
        || request_l4.len() > out.len()
        || request_l4[0] != 8
        || request_l4[1] != 0
    {
        return None;
    }
    let len = request_l4.len();
    let dst = &mut out[..len];
    dst.copy_from_slice(request_l4);
    dst[0] = 0; // Echo Reply
    dst[2] = 0;
    dst[3] = 0;
    let csum = inet_checksum(dst);
    dst[2..4].copy_from_slice(&csum.to_be_bytes());
    Some(len)
}

/// Parameters for single-pass Ethernet II + IPv4 + UDP frame assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UdpFrameSpec {
    pub src_mac: [u8; 6],
    pub dst_mac: [u8; 6],
    pub src_ip: [u8; 4],
    pub dst_ip: [u8; 4],
    pub ip_id: u16,
    pub src_port: u16,
    pub dst_port: u16,
}

/// Assembles an Ethernet II + IPv4 + UDP + payload frame in a single contiguous buffer (eliminating
/// intermediate L4/L3 copies) with zero heap allocations.
pub fn build_udp_ipv4_eth_frame_into(
    spec: UdpFrameSpec,
    payload: &[u8],
    frame: &mut [u8],
) -> Option<usize> {
    if payload.len() > MAX_UDP_PAYLOAD {
        return None;
    }
    let udp_len = 8 + payload.len();
    let ip_len = 20 + udp_len;
    let frame_len = 14 + ip_len;
    if frame_len > MAX_ETH_FRAME || frame_len > frame.len() {
        return None;
    }
    let out = &mut frame[..frame_len];
    // Ethernet II header (0..14)
    out[0..6].copy_from_slice(&spec.dst_mac);
    out[6..12].copy_from_slice(&spec.src_mac);
    out[12..14].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    // IPv4 header (14..34)
    out[14] = 0x45;
    out[15] = 0;
    out[16..18].copy_from_slice(&(ip_len as u16).to_be_bytes());
    out[18..20].copy_from_slice(&spec.ip_id.to_be_bytes());
    out[20..22].copy_from_slice(&0x4000u16.to_be_bytes()); // DF
    out[22] = 64;
    out[23] = IP_PROTO_UDP;
    out[24] = 0;
    out[25] = 0;
    out[26..30].copy_from_slice(&spec.src_ip);
    out[30..34].copy_from_slice(&spec.dst_ip);
    let ip_csum = inet_checksum(&out[14..34]);
    out[24..26].copy_from_slice(&ip_csum.to_be_bytes());
    // UDP header (34..42) + payload (42..frame_len)
    out[34..36].copy_from_slice(&spec.src_port.to_be_bytes());
    out[36..38].copy_from_slice(&spec.dst_port.to_be_bytes());
    out[38..40].copy_from_slice(&(udp_len as u16).to_be_bytes());
    out[40] = 0;
    out[41] = 0;
    out[42..frame_len].copy_from_slice(payload);
    let udp_csum = l4_checksum(spec.src_ip, spec.dst_ip, IP_PROTO_UDP, &out[34..frame_len]);
    let final_csum = if udp_csum == 0 { 0xFFFF } else { udp_csum };
    out[40..42].copy_from_slice(&final_csum.to_be_bytes());
    Some(frame_len)
}

/// Builds the RFC 8446 §4.4.3 server `CertificateVerify` signed message into a stack buffer with
/// zero heap allocations. Rejects empty or > 64-byte transcript hashes fail-closed.
pub fn build_tls13_certificate_verify_msg(
    transcript_hash: &[u8],
    out: &mut [u8; TLS13_VERIFY_MSG_MAX],
) -> Option<usize> {
    if transcript_hash.is_empty() || transcript_hash.len() > 64 {
        return None;
    }
    let ctx_len = TLS13_SERVER_CERT_VERIFY_CTX.len();
    out[..64].fill(0x20);
    out[64..64 + ctx_len].copy_from_slice(TLS13_SERVER_CERT_VERIFY_CTX);
    out[64 + ctx_len] = 0x00;
    let total = 64 + ctx_len + 1 + transcript_hash.len();
    out[64 + ctx_len + 1..total].copy_from_slice(transcript_hash);
    Some(total)
}

/// TLS record content types defined in RFC 8446 §5.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TlsContentType {
    ChangeCipherSpec = 20,
    Alert = 21,
    Handshake = 22,
    ApplicationData = 23,
}

impl TlsContentType {
    /// Decodes a TLS record content-type byte fail-closed.
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            20 => Some(Self::ChangeCipherSpec),
            21 => Some(Self::Alert),
            22 => Some(Self::Handshake),
            23 => Some(Self::ApplicationData),
            _ => None,
        }
    }
}

/// Decoded 5-byte TLS record header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsRecordHeader {
    pub content_type: TlsContentType,
    pub legacy_version: u16,
    pub payload_len: u16,
}

/// Validation errors for TLS 1.3 record framing/parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsRecordError {
    TruncatedHeader,
    InvalidContentType,
    UnsupportedLegacyVersion,
    RecordOverflow,
    TruncatedPayload,
    OutputTooSmall,
}

/// Parses and validates a TLS 1.3 record header + payload slice with zero allocations.
pub fn parse_tls_record(raw: &[u8]) -> Result<(TlsRecordHeader, &[u8]), TlsRecordError> {
    if raw.len() < TLS_RECORD_HEADER_LEN {
        return Err(TlsRecordError::TruncatedHeader);
    }
    let content_type =
        TlsContentType::from_byte(raw[0]).ok_or(TlsRecordError::InvalidContentType)?;
    let legacy_version = u16::from_be_bytes([raw[1], raw[2]]);
    // RFC 8446 §5.1: legacy_record_version is 0x0303 (or 0x0301 on initial ClientHello).
    if legacy_version != 0x0303 && legacy_version != 0x0301 {
        return Err(TlsRecordError::UnsupportedLegacyVersion);
    }
    let payload_len = u16::from_be_bytes([raw[3], raw[4]]);
    let max_len = match content_type {
        TlsContentType::ApplicationData => TLS13_MAX_CIPHERTEXT_LEN,
        _ => TLS_MAX_PLAINTEXT_LEN,
    };
    if (payload_len as usize) > max_len {
        return Err(TlsRecordError::RecordOverflow);
    }
    let total = TLS_RECORD_HEADER_LEN + (payload_len as usize);
    if raw.len() < total {
        return Err(TlsRecordError::TruncatedPayload);
    }
    Ok((
        TlsRecordHeader {
            content_type,
            legacy_version,
            payload_len,
        },
        &raw[TLS_RECORD_HEADER_LEN..total],
    ))
}

/// Frames a TLS 1.3 record directly into a caller-owned slice with zero heap allocations.
pub fn frame_tls_record_into(
    content_type: TlsContentType,
    payload: &[u8],
    out: &mut [u8],
) -> Result<usize, TlsRecordError> {
    let max_len = match content_type {
        TlsContentType::ApplicationData => TLS13_MAX_CIPHERTEXT_LEN,
        _ => TLS_MAX_PLAINTEXT_LEN,
    };
    if payload.len() > max_len {
        return Err(TlsRecordError::RecordOverflow);
    }
    let total = TLS_RECORD_HEADER_LEN + payload.len();
    if out.len() < total {
        return Err(TlsRecordError::OutputTooSmall);
    }
    out[0] = content_type as u8;
    out[1] = 0x03;
    out[2] = 0x03;
    out[3..5].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    out[TLS_RECORD_HEADER_LEN..total].copy_from_slice(payload);
    Ok(total)
}

#[inline]
fn write_u8_dec(v: u8, out: &mut [u8]) -> usize {
    if v >= 100 {
        out[0] = b'0' + (v / 100);
        out[1] = b'0' + ((v / 10) % 10);
        out[2] = b'0' + (v % 10);
        3
    } else if v >= 10 {
        out[0] = b'0' + (v / 10);
        out[1] = b'0' + (v % 10);
        2
    } else {
        out[0] = b'0' + v;
        1
    }
}

#[inline]
fn format_usize_hex_crlf(mut v: usize, out: &mut [u8; 18]) -> usize {
    let mut digits = [0u8; 16];
    let mut count = 0usize;
    loop {
        digits[count] = HEX_LOWER[v & 0x0F];
        count += 1;
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    for i in 0..count {
        out[i] = digits[count - 1 - i];
    }
    out[count] = b'\r';
    out[count + 1] = b'\n';
    count + 2
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn fold_checksum(mut sum: u64) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

#[inline]
fn accumulate_ones_complement(data: &[u8]) -> u64 {
    let mut sum = 0u64;
    let (chunks, rem) = data.as_chunks::<4>();
    for &c in chunks {
        sum += u32::from_be_bytes(c) as u64;
    }
    let mut i = 0usize;
    while i + 1 < rem.len() {
        sum += u16::from_be_bytes([rem[i], rem[i + 1]]) as u64;
        i += 2;
    }
    if i < rem.len() {
        sum += (rem[i] as u64) << 8;
    }
    sum
}
