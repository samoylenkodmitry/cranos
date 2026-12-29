use cranos_runtime::checkpoint;
use cranos_runtime::sntp::{self, SntpSample};

use super::super::{NET_STATE, cpu, is_airgap, is_ready};
use super::arp::resolve_route_and_mac_async;
use super::pool::{ClientSntpSlot, MAX_CLIENT_SNTP};

struct SntpSlotGuard(u64);

impl Drop for SntpSlotGuard {
    fn drop(&mut self) {
        if let Some(st) = NET_STATE.lock().as_mut()
            && let Some(pos) = st.client.sntp.position(|s| s.id == self.0)
        {
            st.client.sntp.swap_remove(pos);
        }
    }
}

/// Sends one non-blocking RFC 4330 SNTPv4 UDP request and waits cooperatively for a valid reply.
pub async fn sntp_query_async(
    dst_ip: [u8; 4],
    dst_port: u16,
    timeout_ms: u64,
) -> Result<SntpSample, &'static str> {
    if is_airgap() {
        return Err("airgap mode active");
    }
    if !is_ready() {
        return Err("no network interface ready");
    }
    let (route, dst_mac) = resolve_route_and_mac_async(None, dst_ip, 800)
        .await
        .map_err(|_| "ARP resolve for SNTP failed")?;

    let (slot_id, t1_mono_ns) = {
        if is_airgap() {
            return Err("airgap mode active");
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("NIC missing")?;
        if st.client.sntp.len() >= MAX_CLIENT_SNTP {
            return Err("too many concurrent SNTP queries");
        }
        let id = st.client.alloc_id();
        let sport = st.engine.alloc_ephemeral_port();
        let t1 = cpu::now_nanos();
        let seed = t1.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ id.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let orig_secs = ((seed >> 32) as u32) | 1;
        let orig_frac = (seed as u32) | 1;
        let req = sntp::build_request(orig_secs, orig_frac);
        let _ = st.client.sntp.push(ClientSntpSlot {
            id,
            iface: route.iface,
            dst_ip,
            dst_port,
            sport,
            orig_secs,
            orig_frac,
            t1_mono_ns: t1,
            rejected: 0,
            result: None,
        });
        if !st.send_udp_on(
            route.iface,
            dst_mac,
            route.local_ip,
            dst_ip,
            sport,
            dst_port,
            &req,
        ) {
            if let Some(pos) = st.client.sntp.position(|s| s.id == id) {
                st.client.sntp.swap_remove(pos);
            }
            return Err("SNTP transmit failed");
        }
        (id, t1)
    };
    let _guard = SntpSlotGuard(slot_id);

    let deadline = t1_mono_ns.saturating_add(timeout_ms.clamp(250, 5_000) * 1_000_000);
    loop {
        checkpoint().await;
        if is_airgap() {
            return Err("airgap mode active");
        }
        let now = cpu::now_nanos();
        let rejected = {
            let mut guard = NET_STATE.lock();
            let st = guard.as_mut().ok_or("NIC missing")?;
            if !st
                .engine
                .router
                .interface(route.iface)
                .is_some_and(|i| i.is_routable())
            {
                return Err("network interface link down");
            }
            let Some(slot) = st.client.sntp.find_mut(|s| s.id == slot_id) else {
                return Err("SNTP slot missing");
            };
            if let Some(sample) = slot.result.take() {
                return Ok(sample);
            }
            slot.rejected
        };
        if now >= deadline {
            return if rejected > 0 {
                Err("SNTP reply rejected")
            } else {
                Err("SNTP query timed out")
            };
        }
    }
}
