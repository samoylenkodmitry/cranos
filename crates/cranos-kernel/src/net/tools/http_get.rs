use alloc::string::String;
use alloc::vec::Vec;

use cranos_net::device::BUF_SIZE;
use cranos_net::http::{build_http_get_request, parse_http_get_url};
use cranos_net::tcp_stream::{HandshakeStep, classify_syn_reply};
use cranos_net::wire::{TCP_ACK, TCP_FIN, TCP_PSH, TCP_RST, TCP_SYN, parse_tcp_ipv4_frame};

use crate::cpu;
use crate::fb;

use super::super::listener::TcpTuple;
use super::super::stack::{NET_STATE, is_ready};
use super::status::dns_resolve;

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
