//! Networking on the BSP. A lease owns both the return path and its pending
//! packets. Closing the window drops the lease even in the middle of a transfer.
use super::{ETH_TYPE_IPV4, NET_STATE, NetStack, cpu, is_airgap, is_ready};
use crate::sync::{SpinMutex, SpinMutexGuard};
use cranos_runtime::{
    guest_net::{Link, Ports, Router, VrPeerGrant},
    surface::Binding,
};

type Routers = [Option<(Binding, Router, Option<VrPeerGrant>)>; cranos_runtime::guest_memory::SLOTS];
static ACTIVE: SpinMutex<Routers> = SpinMutex::new([const { None }; cranos_runtime::guest_memory::SLOTS]);
fn active() -> SpinMutexGuard<'static, Routers> {
    ACTIVE.lock()
}
fn link(st: &NetStack) -> Link {
    Link {
        ip: st.ip,
        mask: st.mask,
        gateway: st.gw,
        dns: st.dns,
    }
}

fn vr_grants_conflict(a: VrPeerGrant, b: VrPeerGrant) -> bool {
    if a.tcp_port == b.tcp_port {
        return true;
    }
    if let (Some(ua), Some(ub)) = (a.udp_ports, b.udp_ports)
        && ua.first() <= ub.last()
        && ub.first() <= ua.last()
    {
        return true;
    }
    false
}

pub struct Lease(Binding);
impl Lease {
    pub fn open_with_grants(
        id: Binding,
        web: bool,
        extra: Option<Ports>,
        vr_grant: Option<VrPeerGrant>,
    ) -> Result<Self, String> {
        if is_airgap() || !is_ready() {
            return Err("Host networking unavailable".into());
        }
        let mut guard = NET_STATE.lock();
        let st = guard.as_mut().ok_or("Network unavailable")?;
        if st.ip == [0; 4] || (web && (st.gw == [0; 4] || st.dns == [0; 4])) {
            return Err("Missing network configuration".into());
        }
        let mut routers = active();
        if routers.iter().flatten().any(|(owner, _, _)| *owner == id) {
            return Err("duplicate guest network lease".into());
        }
        if let Some(grant) = vr_grant
            && routers
                .iter()
                .flatten()
                .filter_map(|(_, _, existing)| *existing)
                .any(|existing| vr_grants_conflict(existing, grant))
        {
            return Err("conflicting VR streaming port grant already active".into());
        }
        let index = routers
            .iter()
            .position(Option::is_none)
            .ok_or("no free network slot")?;
        if web {
            for hop in [st.gw, st.next_hop(st.dns)] {
                if st.arp_lookup(hop).is_none() {
                    st.send_arp(1, [0; 6], hop, [0xff; 6]);
                }
            }
        }
        if let Some(grant) = vr_grant
            && st.arp_lookup(grant.peer).is_none()
        {
            st.send_arp(1, [0; 6], grant.peer, [0xff; 6]);
        }
        let router = Router::for_slot_with_grants(
            link(st),
            cpu::now_nanos() as u16,
            web,
            extra,
            vr_grant,
            index,
        )
        .ok_or("invalid network grant or slot")?;
        routers[index] = Some((id, router, vr_grant));
        Ok(Self(id))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(slot) = active()
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|(id, _, _)| *id == self.0))
        {
            *slot = None;
        }
    }
}

pub fn status(id: Binding) -> String {
    let slot = active();
    if let Some((_, r, _)) = slot.iter().flatten().find(|(owner, _, _)| *owner == id) {
        format!(
            r#"{{"sent":{},"received":{},"denied":{},"dropped":{},"peak_queued":{}}}"#,
            r.sent, r.received, r.denied, r.dropped, r.high_water
        )
    } else {
        "null".into()
    }
}

pub fn readable(id: Binding) -> bool {
    active()
        .iter()
        .flatten()
        .any(|(owner, router, _)| *owner == id && router.readable())
}

pub(super) fn incoming(st: &NetStack, packet: &[u8]) -> bool {
    if is_airgap() {
        return false;
    }
    let now = cpu::now_nanos() / 1_000_000_000;
    let mut routers = active();
    for slot in routers.iter_mut() {
        let Some((_, router, _)) = slot.as_mut() else {
            continue;
        };
        if router.link != link(st) {
            *slot = None;
        } else if router.incoming(packet, now) {
            return true;
        }
    }
    false
}

fn pop_packet(id: Binding, expected_link: Option<Link>, page: &mut [u8]) -> Option<usize> {
    let mut routers = active();
    let slot = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|(owner, _, _)| *owner == id))?;
    let (_, r, _) = slot.as_mut()?;
    if let Some(cur) = expected_link
        && r.link != cur
    {
        *slot = None;
        return None;
    }
    match r.pop() {
        Some(packet) => {
            page.get_mut(..packet.len())?.copy_from_slice(&packet);
            Some(packet.len())
        }
        None => Some(0),
    }
}

// Safe to call directly from BSP or dedicated SMP AP cores. Lock order is always
// `NET_STATE` -> `ACTIVE` so cross-core RX/TX never deadlocks with `net::poll()`.
// A full NIC queue or an unresolved link-layer address drops one packet; Linux retries.
pub fn transfer(id: Binding, page: &mut [u8], send: bool) -> Option<usize> {
    if is_airgap() || !is_ready() {
        return None;
    }
    if !send {
        // Fast path: pop an already-queued RX packet without contending on `NET_STATE`.
        let fast = pop_packet(id, None, page)?;
        if fast > 0 {
            return Some(fast);
        }
        // Queue was empty: opportunistically drain fresh NIC RX frames directly on this core
        // (`NET_STATE` -> `ACTIVE`) so VR tracking/control packets never wait for BSP UI redraws.
        if let Some(mut guard) = NET_STATE.try_lock()
            && let Some(st) = guard.as_mut()
        {
            st.pump_guest_rx_ap(32);
            return pop_packet(id, Some(link(st)), page);
        }
        return pop_packet(id, None, page);
    }

    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    let mut routers = active();
    let slot = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|(owner, _, _)| *owner == id))?;
    let (_, r, _) = slot.as_mut()?;
    if r.link != link(st) {
        *slot = None;
        return None;
    }
    let Some(dst) = r.outgoing(page, cpu::now_nanos() / 1_000_000_000) else {
        return Some(0);
    };
    let hop = st.next_hop(dst);
    if let Some(mac) = st.arp_lookup(hop) {
        if st.send_eth(mac, ETH_TYPE_IPV4, page) {
            return Some(page.len());
        }
    } else {
        st.send_arp(1, [0; 6], hop, [0xff; 6]);
    }
    r.dropped += 1;
    Some(0)
}
