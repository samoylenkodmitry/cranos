use cranos_runtime::checkpoint;
use cranos_runtime::kernel_core_loop_hotpath::encode_dns_a_query_into;

use super::super::{NET_STATE, cpu, is_ready, parse_ipv4};
use super::arp::resolve_route_and_mac_async;
use super::pool::{ClientDnsSlot, MAX_CLIENT_DNS};

struct DnsSlotGuard(u64);

impl Drop for DnsSlotGuard {
    fn drop(&mut self) {
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.dns.position(|s| s.id == self.0)
        {
            st.client.dns.swap_remove(pos);
        }
    }
}

/// Resolves a hostname via raw UDP DNS A-record query without blocking the desktop loop.
pub async fn dns_resolve_async(host: &str) -> Result<[u8; 4], &'static str> {
    if let Some(ip) = parse_ipv4(host) {
        return Ok(ip);
    }
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }

    let (dns_iface, dns_ip) = {
        let guard = NET_STATE.lock();
        let st = guard.as_ref().ok_or("NIC missing")?;
        st.engine
            .router
            .interfaces()
            .iter()
            .filter(|i| i.is_routable() && i.ipv4.is_some_and(|l| l.dns != [0; 4]))
            .min_by_key(|i| (i.priority, i.id))
            .and_then(|i| Some((i.id, i.ipv4?.dns)))
            .ok_or("no IP/DNS configured (run DHCP first)")?
    };

    let (route, dns_mac) = resolve_route_and_mac_async(Some(dns_iface), dns_ip, 600)
        .await
        .map_err(|_| "ARP resolve for DNS failed")?;

    let mut q_buf = [0u8; 300];
    let q_len = encode_dns_a_query_into(host, 0, &mut q_buf)?;
    let q = &mut q_buf[..q_len];

    let (slot_id, sport) = {
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        if st.client.dns.len() >= MAX_CLIENT_DNS {
            return Err("too many concurrent DNS queries");
        }
        let id = st.client.alloc_id();
        let sport = st.engine.alloc_ephemeral_port();
        let txid = (0x5A00u16 ^ (cpu::now_nanos() as u16)).wrapping_add(id as u16);
        q[0..2].copy_from_slice(&txid.to_be_bytes());
        let _ = st.client.dns.push(ClientDnsSlot {
            id,
            iface: route.iface,
            sport,
            txid,
            result: None,
        });
        st.send_udp_on(route.iface, dns_mac, route.local_ip, dns_ip, sport, 53, q);
        (id, sport)
    };
    let _guard = DnsSlotGuard(slot_id);

    let t0 = cpu::now_nanos();
    let deadline = t0.saturating_add(1_500_000_000);
    let mut retried = false;
    loop {
        checkpoint().await;
        let now = cpu::now_nanos();
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if let Some(slot) = st.client.dns.find_mut(|s| s.id == slot_id)
                && let Some(res) = slot.result.take()
            {
                return res;
            }
            if !retried && now >= t0.saturating_add(750_000_000) {
                retried = true;
                st.send_udp_on(route.iface, dns_mac, route.local_ip, dns_ip, sport, 53, q);
            }
        }
        if now >= deadline {
            return Err("DNS query timed out");
        }
    }
}
