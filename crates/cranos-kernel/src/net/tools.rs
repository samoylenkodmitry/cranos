//! Synchronous diagnostic, capture, and blocking TCP/HTTP client tools layered over `cranos-net`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_net::device::{BUF_SIZE, TcpTuple as NetTcpTuple};
use cranos_net::dhcp::{DhcpAuditCollector, build_discover_probe_packet, build_inform_packet};
use cranos_net::http::{build_http_get_request, parse_http_get_url};
use cranos_net::tcp_stream::{
    HandshakeStep, PingCollector, PortProbeState, PortScanCollector, TCP_SYN_MSS_OPT,
    TcpStreamCore, classify_syn_reply,
};
use cranos_net::wire::{
    IP_PROTO_ICMP, PING_ICMP_LEN, PcapWriter, TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN,
    build_icmp_echo_request_into, format_ipv4_buf, parse_icmp_ipv4_frame, parse_mac,
    parse_tcp_ipv4_frame, write_arp_scan_line_into, write_sniff_frame_desc_into,
};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_arp_resolve_err_into, write_net_tcp_refused_err_into, write_net_tcp_timeout_err_into,
};

use crate::cpu;
use crate::fb;

use super::client::{block_on_net, dns_resolve_async};
use super::listener::TcpTuple;
use super::stack::{NET_STATE, is_airgap, is_ready};

pub fn info_report() -> String {
    if is_airgap() {
        return String::from(
            "AIR-GAP MODE active (\\EFI\\cranos\\airgap): network hardware disabled",
        );
    }
    if !is_ready() {
        return String::from("no bare-metal network interface initialized");
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return String::from("offline");
    };
    st.engine
        .format_info_report(st.api_requests_served, st.vnc_port())
}

pub fn run_dhcp_refresh() -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let now = cpu::now_nanos();
    let mut up_count = 0usize;
    let mut started = 0usize;
    let mut already = 0usize;
    for idx in 0..st.engine.ifaces.len() {
        if !st.sync_interface_link(idx, now) {
            continue;
        }
        up_count += 1;
        if st.engine.ifaces[idx].acquiring.is_some() {
            already += 1;
        } else {
            st.begin_address(idx, now, 1_000_000_000);
            started += 1;
        }
    }
    if up_count == 0 {
        return Err("no Ethernet link");
    }
    if started == 0 && already > 0 {
        return Ok(String::from("DHCP already in progress"));
    }
    Ok(String::from(
        "DHCP renewal started. Check network status for the address.",
    ))
}

/// Resolves a hostname via raw UDP DNS A-record query to an active interface's DHCP DNS server.
pub fn dns_resolve(host: &str) -> Result<[u8; 4], &'static str> {
    block_on_net(dns_resolve_async(host))
}

/// Sends raw ICMP Echo Requests and measures exact hardware TSC round-trip latency in microseconds.
pub fn ping(target: &str, count: usize) -> Result<String, &'static str> {
    let dst_ip = dns_resolve(target)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let n_pings = count.clamp(1, 8);
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let (route, dst_mac) = st
        .resolve_route_and_mac(None, dst_ip, 800)
        .ok_or("ARP resolution failed for target/gateway")?;
    let ident = 0x434Fu16; // "CO"
    let mut collector = PingCollector::new();
    let mut buf = [0u8; BUF_SIZE];

    for seq in 1..=(n_pings as u16) {
        let mut icmp = [0u8; PING_ICMP_LEN];
        build_icmp_echo_request_into(ident, seq, &mut icmp);

        let t0 = cpu::now_nanos();
        st.send_ipv4_raw_on(
            route.iface,
            dst_mac,
            route.local_ip,
            dst_ip,
            IP_PROTO_ICMP,
            &icmp,
        );
        let deadline = t0 + 900_000_000;
        while cpu::now_nanos() < deadline {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == route.iface
                    && let Some(r) = parse_icmp_ipv4_frame(f)
                    && r.src_ip == dst_ip
                    && r.icmp_type == 0
                    && r.ident == ident
                    && r.seq == seq
                {
                    collector.record_us(cpu::now_nanos().saturating_sub(t0) / 1_000);
                    break;
                }
                st.handle_background_frame(rx_iface, f);
            }
            core::hint::spin_loop();
        }
        fb::pump_live_without_net();
    }

    Ok(collector.format_summary(target, dst_ip, n_pings))
}

/// Sweeps the active `/24` LAN subnet with raw ARP Who-Has probes to discover live hardware hosts.
pub fn arp_scan_lan() -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let Some((iface_id, local_ip, gw)) = st
        .engine
        .router
        .primary_interface()
        .filter(|i| i.is_routable())
        .and_then(|i| Some((i.id, i.ipv4?.ip, i.ipv4?.gw)))
    else {
        return Err("no local IPv4 (run DHCP first)");
    };
    let base = [local_ip[0], local_ip[1], local_ip[2]];
    let mut buf = [0u8; BUF_SIZE];
    let mut found: Vec<([u8; 4], [u8; 6])> = Vec::with_capacity(8);

    // Send probes in 16-host bursts while harvesting replies between bursts
    for host in 1..=254u8 {
        let target = [base[0], base[1], base[2], host];
        if target == local_ip {
            continue;
        }
        st.send_arp_on(iface_id, 1, [0; 6], target, [0xFF; 6]);
        if (host & 0x0F) == 0 {
            let dl = cpu::now_nanos() + 25_000_000;
            while cpu::now_nanos() < dl {
                if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                    st.handle_background_frame(rx_iface, &buf[..n]);
                }
                core::hint::spin_loop();
            }
            fb::pump_live_without_net();
        }
    }
    let tail_dl = cpu::now_nanos() + 250_000_000;
    while cpu::now_nanos() < tail_dl {
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            st.handle_background_frame(rx_iface, &buf[..n]);
        }
        core::hint::spin_loop();
    }

    if let Some(iface) = st.engine.router.interface(iface_id) {
        for (ip, mac) in iface.neighbors.iter() {
            if ip[0] == base[0] && ip[1] == base[1] && ip[2] == base[2] {
                found.push((ip, mac));
            }
        }
    }
    found.sort_by_key(|(ip, _)| ip[3]);
    let mut ip_buf = [0u8; 15];
    let ip_n = format_ipv4_buf(local_ip, &mut ip_buf);
    let ip_s = core::str::from_utf8(&ip_buf[..ip_n]).unwrap_or("0.0.0.0");
    let mut out = String::with_capacity(96 + found.len().min(40) * 48);
    let _ = writeln!(
        out,
        "ARP LAN scan {}.{}.{}.0/24 ({} live host(s) + self {}):",
        base[0],
        base[1],
        base[2],
        found.len(),
        ip_s
    );
    for (ip, mac) in found.iter().take(40) {
        write_arp_scan_line_into(&mut out, *ip, *mac, *ip == gw);
    }
    Ok(out)
}

/// Performs a raw TCP SYN port scan against a host (sends SYN, classifies SYN-ACK=OPEN, RST=CLOSED).
pub fn tcp_port_scan(target: &str, ports: &[u16]) -> Result<String, &'static str> {
    let dst_ip = dns_resolve(target)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let default_ports: &[u16] = &[22, 53, 80, 443, 445, 3000, 3389, 5432, 8080, 8443, 9090];
    let list = if ports.is_empty() {
        default_ports
    } else {
        ports
    };
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let (route, dst_mac) = st
        .resolve_route_and_mac(None, dst_ip, 800)
        .ok_or("ARP resolution failed")?;
    let mut scan = PortScanCollector::new();
    let mut buf = [0u8; BUF_SIZE];

    for &port in list.iter().take(24) {
        let sport = st.engine.alloc_ephemeral_port();
        let seq = 0x2200_0000u32.wrapping_add(port as u32);
        let tuple = TcpTuple {
            iface: route.iface,
            local_ip: route.local_ip,
            local_port: sport,
            peer_mac: dst_mac,
            peer_ip: dst_ip,
            peer_port: port,
        };
        st.send_tcp_on(tuple, seq, 0, TCP_SYN, &[]);

        let deadline = cpu::now_nanos() + 180_000_000;
        let mut state = PortProbeState::Filtered;
        while cpu::now_nanos() < deadline {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == route.iface {
                    match classify_syn_reply(f, dst_ip, port, sport) {
                        HandshakeStep::Established { .. } => {
                            state = PortProbeState::Open;
                            st.send_tcp_on(tuple, seq.wrapping_add(1), 0, TCP_RST, &[]);
                            break;
                        }
                        HandshakeStep::Refused => {
                            state = PortProbeState::Closed;
                            break;
                        }
                        HandshakeStep::Ignored => {}
                    }
                }
                st.handle_background_frame(rx_iface, f);
            }
            core::hint::spin_loop();
        }
        scan.record(port, state);
        fb::pump_live_without_net();
    }
    Ok(scan.format_summary(target, dst_ip))
}

/// Captures raw wire frames off all active interfaces for `duration_ms` (promiscuous capture) and decodes them.
pub fn sniff_wire(duration_ms: u64) -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(100, 3000);
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    st.engine.set_promisc_all(true);
    let mut lines_buf = String::with_capacity(1536);
    let mut line_count = 0usize;
    let mut total = 0usize;
    let mut buf = [0u8; BUF_SIZE];
    let deadline = cpu::now_nanos() + ms * 1_000_000;
    while cpu::now_nanos() < deadline {
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            total += 1;
            let f = &buf[..n];
            if line_count < 24 && f.len() >= 14 {
                lines_buf.push_str("  ");
                write_sniff_frame_desc_into(&mut lines_buf, f);
                lines_buf.push('\n');
                line_count += 1;
            }
            st.handle_background_frame(rx_iface, f);
        }
        fb::pump_live_without_net();
        core::hint::spin_loop();
    }
    st.engine.set_promisc_all(false);
    let mut out = String::with_capacity(48 + lines_buf.len());
    let _ = writeln!(out, "Raw wire capture ({ms}ms): {total} frames");
    out.push_str(&lines_buf);
    Ok(out)
}

/// Performs a bare-metal TCP + HTTP/1.1 GET request (e.g. `http://192.168.50.1/` or `host:port/path`).
pub fn http_get(url_or_host: &str) -> Result<String, &'static str> {
    let target = parse_http_get_url(url_or_host);
    let host = target.host;
    let port = target.port;
    let path = target.path;
    let dst_ip = dns_resolve(host)?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let (route, dst_mac) = st
        .resolve_route_and_mac(None, dst_ip, 800)
        .ok_or("ARP resolve failed")?;
    let sport = st.engine.alloc_ephemeral_port();
    let mut our_seq = 0x3300_0000u32.wrapping_add((cpu::now_nanos() as u32) & 0xFFFF);
    let tuple = TcpTuple {
        iface: route.iface,
        local_ip: route.local_ip,
        local_port: sport,
        peer_mac: dst_mac,
        peer_ip: dst_ip,
        peer_port: port,
    };

    // 1. TCP SYN -> SYN-ACK
    st.send_tcp_on(tuple, our_seq, 0, TCP_SYN, &[]);
    let mut peer_seq = 0u32;
    let mut connected = false;
    let mut buf = [0u8; BUF_SIZE];
    let dl1 = cpu::now_nanos() + 1_500_000_000;
    while cpu::now_nanos() < dl1 {
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            let f = &buf[..n];
            if rx_iface == route.iface {
                match classify_syn_reply(f, dst_ip, port, sport) {
                    HandshakeStep::Established { peer_seq: ps, .. } => {
                        peer_seq = ps;
                        our_seq = our_seq.wrapping_add(1);
                        connected = true;
                        break;
                    }
                    HandshakeStep::Refused => return Err("TCP connection refused (RST)"),
                    HandshakeStep::Ignored => {}
                }
            }
            st.handle_background_frame(rx_iface, f);
        }
        core::hint::spin_loop();
    }
    if !connected {
        return Err("TCP connect timed out");
    }

    // 2. ACK + HTTP/1.1 GET
    let req = build_http_get_request(path, host);
    st.send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK | TCP_PSH, &req);
    our_seq = our_seq.wrapping_add(req.len() as u32);

    // 3. Receive response chunks up to 2.5 KiB
    let mut resp = Vec::with_capacity(2600);
    let dl2 = cpu::now_nanos() + 2_000_000_000;
    while cpu::now_nanos() < dl2 && resp.len() < 2600 {
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            let f = &buf[..n];
            if rx_iface == route.iface
                && let Some(seg) = parse_tcp_ipv4_frame(f)
                && seg.src_ip == dst_ip
                && seg.src_port == port
                && seg.dst_port == sport
            {
                if !seg.payload.is_empty() && seg.seq == peer_seq {
                    let take = seg.payload.len().min(2600 - resp.len());
                    resp.extend_from_slice(&seg.payload[..take]);
                    peer_seq = peer_seq.wrapping_add(seg.payload.len() as u32);
                    st.send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK, &[]);
                }
                if (seg.flags & (TCP_FIN | TCP_RST)) != 0 {
                    st.send_tcp_on(
                        tuple,
                        our_seq,
                        peer_seq.wrapping_add(1),
                        TCP_ACK | TCP_FIN,
                        &[],
                    );
                    break;
                }
            }
            st.handle_background_frame(rx_iface, f);
        }
        fb::pump_live_without_net();
        core::hint::spin_loop();
    }
    let text = String::from_utf8_lossy(&resp).into_owned();
    if text.is_empty() {
        Err("HTTP response empty or timed out")
    } else {
        Ok(text)
    }
}

/// Blocking bare-metal outbound TCP stream pinned to its egress interface, with ACK/retransmit and out-of-order reassembly.
pub struct NetTcpStream {
    core: TcpStreamCore,
}

impl NetTcpStream {
    pub fn connect(dst_ip: [u8; 4], dport: u16, timeout_ms: u64) -> Result<Self, String> {
        if !is_ready() {
            return Err(String::from("no Ethernet NIC ready"));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        let (route, dst_mac) = st
            .resolve_route_and_mac(None, dst_ip, 1200)
            .ok_or_else(|| {
                let mut msg = String::with_capacity(40);
                write_net_arp_resolve_err_into(dst_ip, &mut msg);
                msg
            })?;
        let sport = st.engine.alloc_ephemeral_port();
        let isn = 0x3900_0000u32.wrapping_add((cpu::now_nanos() as u32) & 0x00FF_FFFF);
        let tuple = NetTcpTuple {
            iface: route.iface,
            local_ip: route.local_ip,
            local_port: sport,
            peer_mac: dst_mac,
            peer_ip: dst_ip,
            peer_port: dport,
        };
        st.engine
            .send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &TCP_SYN_MSS_OPT, &[]);

        let t0 = cpu::now_nanos();
        let dl = t0 + timeout_ms.clamp(500, 15_000) * 1_000_000;
        let mut next_retry = t0 + 600_000_000;
        let mut buf = [0u8; BUF_SIZE];
        while cpu::now_nanos() < dl {
            let now = cpu::now_nanos();
            if now >= next_retry {
                st.engine
                    .send_tcp_opts_on(tuple, isn, 0, TCP_SYN, &TCP_SYN_MSS_OPT, &[]);
                next_retry = now + 800_000_000;
            }
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == tuple.iface {
                    match classify_syn_reply(f, dst_ip, dport, sport) {
                        HandshakeStep::Established { peer_seq, peer_mss } => {
                            let our_seq = isn.wrapping_add(1);
                            st.engine
                                .send_tcp_on(tuple, our_seq, peer_seq, TCP_ACK, &[]);
                            return Ok(Self {
                                core: TcpStreamCore::established(
                                    tuple, our_seq, peer_seq, peer_mss,
                                ),
                            });
                        }
                        HandshakeStep::Refused => {
                            let mut msg = String::with_capacity(48);
                            write_net_tcp_refused_err_into(dst_ip, dport, &mut msg);
                            return Err(msg);
                        }
                        HandshakeStep::Ignored => {}
                    }
                }
                st.handle_background_frame(rx_iface, f);
            }
            core::hint::spin_loop();
        }
        let mut msg = String::with_capacity(48);
        write_net_tcp_timeout_err_into(dst_ip, dport, &mut msg);
        Err(msg)
    }

    pub fn write_all(&mut self, data: &[u8]) -> Result<(), String> {
        if self.core.is_closed() || self.core.is_peer_closed() {
            return Err(String::from("TCP stream closed"));
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        if !st
            .engine
            .router
            .interface(self.core.tuple.iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err(String::from("network interface link down"));
        }
        let mut off = 0usize;
        let mut buf = [0u8; BUF_SIZE];
        while off < data.len() {
            let (seg_seq, seg_end, flags, chunk) = self.core.next_tx_chunk(data, off);
            let mut acked = false;
            for _attempt in 0..8 {
                st.engine
                    .send_tcp_on(self.core.tuple, seg_seq, self.core.peer_seq, flags, chunk);
                let rto = cpu::now_nanos() + 350_000_000;
                while cpu::now_nanos() < rto {
                    if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                        let f = &buf[..n];
                        if rx_iface == self.core.tuple.iface
                            && let Some(tcp) = self.core.match_eth_frame(f)
                        {
                            let res = self.core.ingest_tcp(tcp);
                            if res.need_ack {
                                st.engine.send_tcp_on(
                                    self.core.tuple,
                                    self.core.our_seq,
                                    self.core.peer_seq,
                                    TCP_ACK,
                                    &[],
                                );
                            }
                            if let Some(ack) = res.ack
                                && TcpStreamCore::ack_covers(ack, seg_end)
                            {
                                acked = true;
                                break;
                            }
                            if self.core.is_peer_closed() {
                                return Err(String::from("TCP peer reset during write"));
                            }
                            continue;
                        }
                        st.handle_background_frame(rx_iface, f);
                    }
                    core::hint::spin_loop();
                }
                if acked {
                    break;
                }
            }
            if !acked {
                return Err(String::from("TCP write ACK timed out"));
            }
            off += chunk.len();
        }
        Ok(())
    }

    pub fn read(&mut self, out: &mut [u8], timeout_ms: u64) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        let buffered = self.core.read_buffered(out);
        if buffered > 0 {
            return Ok(buffered);
        }
        if self.core.is_peer_closed() || self.core.is_closed() {
            return Ok(0);
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or_else(|| String::from("NIC missing"))?;
        if !st
            .engine
            .router
            .interface(self.core.tuple.iface)
            .is_some_and(|i| i.is_routable())
        {
            return Err(String::from("network interface link down"));
        }
        let dl = cpu::now_nanos() + timeout_ms.clamp(200, 15_000) * 1_000_000;
        let mut buf = [0u8; BUF_SIZE];
        while cpu::now_nanos() < dl {
            if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
                let f = &buf[..n];
                if rx_iface == self.core.tuple.iface
                    && let Some(tcp) = self.core.match_eth_frame(f)
                {
                    let res = self.core.ingest_tcp(tcp);
                    if res.need_ack {
                        st.engine.send_tcp_on(
                            self.core.tuple,
                            self.core.our_seq,
                            self.core.peer_seq,
                            TCP_ACK,
                            &[],
                        );
                    }
                    let got = self.core.read_buffered(out);
                    if got > 0 {
                        return Ok(got);
                    }
                    if self.core.is_peer_closed() {
                        return Ok(0);
                    }
                    continue;
                }
                st.handle_background_frame(rx_iface, f);
            }
            fb::pump_live_without_net();
            core::hint::spin_loop();
        }
        Err(String::from("TCP read timed out"))
    }

    pub fn close(&mut self) {
        if !self.core.mark_closed() {
            return;
        }
        if let Some(st) = NET_STATE.lock().as_mut() {
            st.engine.send_tcp_on(
                self.core.tuple,
                self.core.our_seq,
                self.core.peer_seq,
                TCP_ACK | TCP_FIN,
                &[],
            );
            self.core.advance_fin_seq();
        }
    }
}

impl Drop for NetTcpStream {
    fn drop(&mut self) {
        self.close();
    }
}

/// Sends a Wake-on-LAN magic packet (102 bytes: 6x 0xFF + 16x target MAC) via both
/// raw Layer-2 EtherType `0x0842` broadcast and UDP `255.255.255.255:9` across active links.
pub fn send_wol(mac_str: &str) -> Result<String, &'static str> {
    let target_mac =
        parse_mac(mac_str).ok_or("invalid MAC address (expected aa:bb:cc:dd:ee:ff)")?;
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    Ok(st.engine.send_wol_all(target_mac))
}

/// Audits the LAN for active and rogue DHCP servers using both RFC 2131 `DHCPINFORM`
/// (instant zero-lease response from configured servers) and passive `DHCPDISCOVER`
/// (catches rogue servers that ignore `DHCPINFORM`). Never sends `DHCPREQUEST`.
pub fn detect_dhcp_servers(duration_ms: u64) -> Result<String, &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(600, 4000);
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    let Some((iface_id, local_ip, local_mac)) = st
        .engine
        .router
        .primary_interface()
        .map(|i| (i.id, i.ip(), i.mac))
    else {
        return Err("NIC missing");
    };
    let now_lo = cpu::now_nanos() as u32;
    let xid_inform = 0x494E_464Fu32 ^ now_lo;
    let xid_disc = 0x524F_4755u32 ^ now_lo.rotate_left(7);
    let inform = build_inform_packet(xid_inform, local_ip, local_mac);
    let probe_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, (now_lo & 0xFF) as u8];
    let disc = build_discover_probe_packet(xid_disc, probe_mac);

    if let Some(ki) = st.engine.iface_by_id(iface_id) {
        ki.hw.set_promisc(true);
    }
    if local_ip != [0; 4] {
        st.send_udp_on(iface_id, [0xFF; 6], local_ip, [255; 4], 68, 67, &inform);
    }
    st.send_udp_on(iface_id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &disc);

    let mut collector = DhcpAuditCollector::new(xid_inform, xid_disc);
    let mut buf = [0u8; BUF_SIZE];
    let start_ns = cpu::now_nanos();
    let deadline = start_ns + ms * 1_000_000;
    let retry_at = start_ns + (ms / 2).min(500) * 1_000_000;
    let mut retried = false;
    while cpu::now_nanos() < deadline {
        if !retried && cpu::now_nanos() >= retry_at {
            retried = true;
            if local_ip != [0; 4] {
                st.send_udp_on(iface_id, [0xFF; 6], local_ip, [255; 4], 68, 67, &inform);
            }
            st.send_udp_on(iface_id, [0xFF; 6], [0; 4], [255; 4], 68, 67, &disc);
        }
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            let f = &buf[..n];
            if rx_iface != iface_id || !collector.observe_frame(f) {
                st.handle_background_frame(rx_iface, f);
            }
        }
        fb::pump_live_without_net();
        core::hint::spin_loop();
    }
    if let Some(ki) = st.engine.iface_by_id(iface_id) {
        ki.hw.set_promisc(false);
    }
    Ok(collector.format_report(ms))
}

/// Captures raw Ethernet frames off active interfaces in promiscuous mode and emits a standard
/// Wireshark-compatible little-endian libpcap binary (`magic = 0xa1b2c3d4`, `LINKTYPE_ETHERNET = 1`).
pub fn capture_pcap(duration_ms: u64) -> Result<(Vec<u8>, usize), &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let ms = duration_ms.clamp(100, 5000);
    const MAX_PCAP_BYTES: usize = 512 * 1024;
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return Err("NIC missing");
    };
    st.engine.set_promisc_all(true);
    let mut pcap = PcapWriter::new(MAX_PCAP_BYTES);
    let mut buf = [0u8; BUF_SIZE];
    let start_ns = cpu::now_nanos();
    let deadline = start_ns + ms * 1_000_000;
    while cpu::now_nanos() < deadline && pcap.has_capacity() {
        if let Some((rx_iface, n)) = st.recv_frame_any(&mut buf) {
            let f = &buf[..n];
            let rel_us = cpu::now_nanos().saturating_sub(start_ns) / 1_000;
            pcap.push_frame(rel_us, f);
            st.handle_background_frame(rx_iface, f);
        }
        fb::pump_live_without_net();
        core::hint::spin_loop();
    }
    st.engine.set_promisc_all(false);
    Ok(pcap.finish())
}
