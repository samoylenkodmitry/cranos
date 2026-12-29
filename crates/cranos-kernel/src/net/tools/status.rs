use alloc::string::String;

use cranos_net::wire::parse_mac;

use crate::cpu;

use super::super::client::{block_on_net, dns_resolve_async};
use super::super::stack::{NET_STATE, is_airgap, is_ready};

pub(super) fn dns_resolve(host: &str) -> Result<[u8; 4], &'static str> {
    block_on_net(dns_resolve_async(host))
}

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
