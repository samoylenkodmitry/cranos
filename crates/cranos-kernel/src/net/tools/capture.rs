use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_net::device::BUF_SIZE;
use cranos_net::dhcp::{DhcpAuditCollector, build_discover_probe_packet, build_inform_packet};
use cranos_net::wire::{PcapWriter, write_sniff_frame_desc_into};

use crate::cpu;
use crate::fb;

use super::super::stack::{NET_STATE, is_ready};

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
