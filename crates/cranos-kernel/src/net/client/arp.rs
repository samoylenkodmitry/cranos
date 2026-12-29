use core::future::Future;

use cranos_runtime::checkpoint;
use cranos_runtime::net_iface::{EgressRoute, IfaceId};

use super::super::{NET_STATE, cpu, is_ready, poll};

/// Drives an async network future synchronously for non-interactive callers (e.g. LLM tools).
pub fn block_on_net<T>(fut: impl Future<Output = T>) -> T {
    cranos_runtime::drive(fut, || {
        poll();
        core::hint::spin_loop();
        Ok(())
    })
}

pub(super) async fn resolve_route_and_mac_async(
    pinned_iface: Option<IfaceId>,
    dst_ip: [u8; 4],
    timeout_ms: u64,
) -> Result<(EgressRoute, [u8; 6]), &'static str> {
    if !is_ready() {
        return Err("no Ethernet NIC ready");
    }
    let route = {
        let guard = NET_STATE.lock();
        let st = guard.as_ref().ok_or("NIC missing")?;
        let route = st
            .engine
            .router
            .select_egress(pinned_iface, dst_ip)
            .ok_or("no route to host")?;
        if let Some(mac) = route.next_hop_mac {
            return Ok((route, mac));
        }
        route
    };

    let wait_ns = (timeout_ms / 3).max(80) * 1_000_000;
    for attempt in 0..3 {
        {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if let Some(mac) = st
                .engine
                .router
                .interface(route.iface)
                .and_then(|i| i.neighbors.lookup(route.next_hop))
            {
                return Ok((route, mac));
            }
            st.send_arp_on(route.iface, 1, [0; 6], route.next_hop, [0xFF; 6]);
        }
        let deadline = cpu::now_nanos().saturating_add(wait_ns);
        loop {
            checkpoint().await;
            {
                let guard = NET_STATE.lock();
                let st = guard.as_ref().ok_or("NIC missing")?;
                if let Some(mac) = st
                    .engine
                    .router
                    .interface(route.iface)
                    .and_then(|i| i.neighbors.lookup(route.next_hop))
                {
                    return Ok((route, mac));
                }
            }
            if cpu::now_nanos() >= deadline {
                break;
            }
        }
        if attempt == 2 {
            break;
        }
    }
    Err("ARP resolve failed")
}
