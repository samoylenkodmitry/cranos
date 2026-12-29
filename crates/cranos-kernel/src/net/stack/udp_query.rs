use alloc::string::String;
use alloc::vec::Vec;

use cranos_net::device::{DesktopLink, InterfaceUiSummary};
use cranos_net::wire::format_ip;
use cranos_runtime::net_iface::{IfaceId, UdpDatagram, UdpSubId};

use super::state::{NET_STATE, is_airgap, is_ready};

pub fn ip_string() -> String {
    if !is_ready() {
        return String::from("offline");
    }
    if let Some(st) = NET_STATE.lock().as_ref()
        && let Some(iface) = st.engine.router.primary_interface()
        && iface.ip() != [0; 4]
    {
        return format_ip(iface.ip());
    }
    String::from("no-ip")
}

pub fn summary_line() -> String {
    if is_airgap() {
        return String::from("AIR-GAP MODE (NIC hardware disabled)");
    }
    if !is_ready() {
        return String::from("No supported Ethernet NIC");
    }
    NET_STATE.lock().as_ref().map_or_else(
        || String::from("offline"),
        |st| st.engine.format_summary_line(st.vnc_port()),
    )
}

/// Allocates an ephemeral UDP/TCP port from the network stack's dynamic port counter.
pub fn alloc_ephemeral_port() -> Result<u16, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut().ok_or("network stack unavailable")?;
    Ok(st.engine.alloc_ephemeral_port())
}

/// Registers an independent UDP consumer on `port` across all active network interfaces.
pub fn subscribe_udp(port: u16, allow_broadcast: bool) -> Result<UdpSubId, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    let mut guard = NET_STATE.lock();
    let st = guard.as_mut().ok_or("network stack unavailable")?;
    st.engine.subscribe_udp(port, allow_broadcast)
}

#[allow(dead_code)]
pub fn unsubscribe_udp(id: UdpSubId) -> bool {
    if is_airgap() {
        return false;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return false;
    };
    st.engine.unsubscribe_udp(id)
}

pub fn drain_udp(id: UdpSubId, out: &mut Vec<UdpDatagram>) {
    if !is_ready() {
        return;
    }
    if let Some(st) = NET_STATE.lock().as_mut() {
        st.engine.drain_udp(id, out);
    }
}

/// Transmits a batch of UDP datagrams on `pinned_iface` (failing closed if down) or via automatic
/// multi-interface egress selection, returning the number of datagrams accepted by hardware.
pub fn udp_send_batch(
    pinned_iface: Option<IfaceId>,
    dst_ip: [u8; 4],
    dst_mac: Option<[u8; 6]>,
    src_port: u16,
    dst_port: u16,
    payloads: &[Vec<u8>],
) -> usize {
    if payloads.is_empty() || !is_ready() {
        return 0;
    }
    let mut guard = NET_STATE.lock();
    let Some(st) = guard.as_mut() else {
        return 0;
    };
    st.engine
        .send_udp_batch(pinned_iface, dst_ip, dst_mac, src_port, dst_port, payloads)
}

/// Returns the primary interface, or `None` before the network starts and without an adapter.
pub fn desktop_link() -> Option<DesktopLink> {
    NET_STATE.lock().as_ref()?.engine.desktop_link()
}

/// Returns the NTP server advertised via DHCP Option 42 on the primary interface, if any.
pub fn dhcp_ntp_server() -> Option<[u8; 4]> {
    if is_airgap() || !is_ready() {
        return None;
    }
    let guard = NET_STATE.lock();
    let st = guard.as_ref()?;
    let primary_id = st.engine.router.primary_interface()?.id;
    let ntp = st.engine.iface_by_id(primary_id)?.dhcp_ntp;
    cranos_runtime::sntp::is_valid_unicast_ipv4(ntp).then_some(ntp)
}

pub fn interface_summaries() -> Vec<InterfaceUiSummary> {
    NET_STATE
        .lock()
        .as_ref()
        .map_or_else(Vec::new, |st| st.engine.interface_summaries())
}
