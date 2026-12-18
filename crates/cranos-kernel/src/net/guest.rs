//! Networking on the BSP. A lease owns both the return path and its pending
//! packets. Closing the window drops the lease even in the middle of a transfer.
use super::{ETH_TYPE_IPV4, IfaceId, NET_STATE, NetStack, cpu, is_airgap, is_ready};
use crate::sync::{SpinMutex, SpinMutexGuard};
use cranos_runtime::{
    guest_net::{Link, Ports, Router, VrPeerGrant},
    surface::Binding,
};

type Routers =
    [Option<(Binding, IfaceId, Router, Option<VrPeerGrant>)>; cranos_runtime::guest_memory::SLOTS];
static ACTIVE: SpinMutex<Routers> =
    SpinMutex::new([const { None }; cranos_runtime::guest_memory::SLOTS]);
fn active() -> SpinMutexGuard<'static, Routers> {
    ACTIVE.lock()
}
fn link_for(st: &NetStack, iface: IfaceId) -> Option<Link> {
    let state = st.router.interface(iface)?;
    if !state.link_up {
        return None;
    }
    let lease = state.ipv4?;
    if !lease.is_configured() {
        return None;
    }
    Some(Link {
        ip: lease.ip,
        mask: lease.mask,
        gateway: lease.gw,
        dns: lease.dns,
    })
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

fn select_egress_link(
    st: &NetStack,
    web: bool,
    vr_grant: Option<VrPeerGrant>,
) -> Option<(IfaceId, Link)> {
    let selected_iface = if let Some(grant) = vr_grant {
        st.router
            .select_egress(None, grant.peer)
            .map(|r| r.iface)
            .or_else(|| st.router.primary_interface().filter(|i| i.is_routable()).map(|i| i.id))
    } else if web {
        st.router
            .interfaces()
            .iter()
            .filter(|i| {
                i.is_routable()
                    && i.ipv4
                        .is_some_and(|l| l.has_gateway() && l.dns != [0; 4])
            })
            .min_by_key(|i| (i.priority, i.id))
            .map(|i| i.id)
    } else {
        st.router
            .primary_interface()
            .filter(|i| i.is_routable())
            .map(|i| i.id)
    }?;
    let cur_link = link_for(st, selected_iface)?;
    if web && (cur_link.gateway == [0; 4] || cur_link.dns == [0; 4]) {
        return None;
    }
    Some((selected_iface, cur_link))
}

/// Returns `true` when host networking currently has a routable interface satisfying
/// the requested guest grants (`web` requires an IPv4 lease with gateway and DNS).
pub fn can_open(web: bool, vr_grant: Option<VrPeerGrant>) -> bool {
    if is_airgap() || !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    select_egress_link(st, web, vr_grant).is_some()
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
        let (selected_iface, cur_link) =
            select_egress_link(st, web, vr_grant).ok_or("Missing network configuration")?;
        let mut routers = active();
        if routers.iter().flatten().any(|(owner, _, _, _)| *owner == id) {
            return Err("duplicate guest network lease".into());
        }
        if let Some(grant) = vr_grant
            && routers
                .iter()
                .flatten()
                .filter_map(|(_, _, _, existing)| *existing)
                .any(|existing| vr_grants_conflict(existing, grant))
        {
            return Err("conflicting VR streaming port grant already active".into());
        }
        let index = routers
            .iter()
            .position(Option::is_none)
            .ok_or("no free network slot")?;
        let lease = st
            .router
            .interface(selected_iface)
            .and_then(|i| i.ipv4)
            .ok_or("Missing network configuration")?;
        if web {
            for hop in [cur_link.gateway, lease.next_hop(cur_link.dns)] {
                let known = st
                    .router
                    .interface(selected_iface)
                    .and_then(|i| i.neighbors.lookup(hop))
                    .is_some();
                if !known {
                    st.send_arp_on(selected_iface, 1, [0; 6], hop, [0xff; 6]);
                }
            }
        }
        if let Some(grant) = vr_grant {
            let hop = lease.next_hop(grant.peer);
            let known = st
                .router
                .interface(selected_iface)
                .and_then(|i| i.neighbors.lookup(hop))
                .is_some();
            if !known {
                st.send_arp_on(selected_iface, 1, [0; 6], hop, [0xff; 6]);
            }
        }
        let router = Router::for_slot_with_grants(
            cur_link,
            cpu::now_nanos() as u16,
            web,
            extra,
            vr_grant,
            index,
        )
        .ok_or("invalid network grant or slot")?;
        routers[index] = Some((id, selected_iface, router, vr_grant));
        Ok(Self(id))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(slot) = active()
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|(id, _, _, _)| *id == self.0))
        {
            *slot = None;
        }
    }
}

pub fn status(id: Binding) -> String {
    let slot = active();
    if let Some((_, _, r, _)) = slot.iter().flatten().find(|(owner, _, _, _)| *owner == id) {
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
        .any(|(owner, _, router, _)| *owner == id && router.readable())
}

pub(super) fn incoming(st: &NetStack, iface: IfaceId, packet: &[u8]) -> bool {
    if is_airgap() {
        return false;
    }
    let now = cpu::now_nanos() / 1_000_000_000;
    let cur = link_for(st, iface);
    let mut routers = active();
    for slot in routers.iter_mut() {
        let Some((_, slot_iface, router, _)) = slot.as_mut() else {
            continue;
        };
        if *slot_iface != iface {
            continue;
        }
        if cur != Some(router.link) {
            *slot = None;
        } else if router.incoming(packet, now) {
            return true;
        }
    }
    false
}

fn pop_packet(id: Binding, st: Option<&NetStack>, page: &mut [u8]) -> Option<usize> {
    let mut routers = active();
    let slot = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|(owner, _, _, _)| *owner == id))?;
    let (_, slot_iface, r, _) = slot.as_mut()?;
    if let Some(st) = st
        && link_for(st, *slot_iface) != Some(r.link)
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
            return pop_packet(id, Some(st), page);
        }
        return pop_packet(id, None, page);
    }

    let mut guard = NET_STATE.lock();
    let st = guard.as_mut()?;
    let mut routers = active();
    let slot = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|(owner, _, _, _)| *owner == id))?;
    let (_, slot_iface, r, _) = slot.as_mut()?;
    let bound_iface = *slot_iface;
    if link_for(st, bound_iface) != Some(r.link) {
        *slot = None;
        return None;
    }
    let Some(dst) = r.outgoing(page, cpu::now_nanos() / 1_000_000_000) else {
        return Some(0);
    };
    if let Some(route) = st.router.select_egress(Some(bound_iface), dst) {
        if let Some(mac) = route.next_hop_mac {
            if st.send_eth_on(bound_iface, mac, ETH_TYPE_IPV4, page) {
                return Some(page.len());
            }
        } else {
            st.send_arp_on(bound_iface, 1, [0; 6], route.next_hop, [0xff; 6]);
        }
    }
    r.dropped += 1;
    Some(0)
}
