use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_net::device::BUF_SIZE;
use cranos_net::tcp_stream::{
    HandshakeStep, PingCollector, PortProbeState, PortScanCollector, classify_syn_reply,
};
use cranos_net::wire::{
    IP_PROTO_ICMP, PING_ICMP_LEN, TCP_RST, TCP_SYN, build_icmp_echo_request_into, format_ipv4_buf,
    parse_icmp_ipv4_frame, write_arp_scan_line_into,
};

use crate::cpu;
use crate::fb;

use super::super::listener::TcpTuple;
use super::super::stack::{NET_STATE, is_ready};
use super::status::dns_resolve;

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
