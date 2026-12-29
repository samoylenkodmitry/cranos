//! Networking on the BSP. A lease owns both the return path and its pending
//! packets. Closing the window drops the lease even in the middle of a transfer.
use super::{ETH_TYPE_IPV4, IfaceId, NET_STATE, NetStack, cpu, is_airgap, is_ready};
use crate::sync::{SpinMutex, SpinMutexGuard};
use alloc::boxed::Box;
use core::sync::atomic::{AtomicUsize, Ordering};
use cranos_runtime::{
    guest_net::{Link, Ports, Router, VrPeerGrant},
    guest_talk::Talk,
    kernel_naga_net_input_pal_hotpath::{
        GuestNetCounters, GuestNetStatusSnapshot, vr_grants_conflict,
        write_guest_net_status_json_into,
    },
    surface::Binding,
};

enum GuestNetSlot {
    Bound {
        id: Binding,
        iface: IfaceId,
        router: Box<Router>,
        vr_grant: Option<VrPeerGrant>,
        talk: Talk,
    },
    Pending {
        id: Binding,
        web: bool,
        extra: Option<Ports>,
        vr_grant: Option<VrPeerGrant>,
        slot_idx: usize,
        asked: bool,
    },
}

impl GuestNetSlot {
    fn id(&self) -> Binding {
        match self {
            Self::Bound { id, .. } | Self::Pending { id, .. } => *id,
        }
    }

    fn vr_grant(&self) -> Option<VrPeerGrant> {
        match self {
            Self::Bound { vr_grant, .. } | Self::Pending { vr_grant, .. } => *vr_grant,
        }
    }
}

type Routers = [Option<GuestNetSlot>; cranos_runtime::guest_memory::SLOTS];
static ACTIVE: SpinMutex<Routers> =
    SpinMutex::new([const { None }; cranos_runtime::guest_memory::SLOTS]);
static BOUND_SLOTS: AtomicUsize = AtomicUsize::new(0);

fn set_slot(slot: &mut Option<GuestNetSlot>, next: Option<GuestNetSlot>) {
    let was_bound = matches!(slot.as_ref(), Some(GuestNetSlot::Bound { .. }));
    let is_bound = matches!(next.as_ref(), Some(GuestNetSlot::Bound { .. }));
    *slot = next;
    match (was_bound, is_bound) {
        (false, true) => {
            BOUND_SLOTS.fetch_add(1, Ordering::Release);
        }
        (true, false) => {
            BOUND_SLOTS.fetch_sub(1, Ordering::Release);
        }
        _ => {}
    }
}

fn active() -> SpinMutexGuard<'static, Routers> {
    ACTIVE.lock()
}
fn link_for(st: &NetStack, iface: IfaceId) -> Option<Link> {
    let state = st.engine.router.interface(iface)?;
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

fn select_egress_link(
    st: &NetStack,
    web: bool,
    vr_grant: Option<VrPeerGrant>,
) -> Option<(IfaceId, Link)> {
    let selected_iface = if let Some(grant) = vr_grant {
        st.engine
            .router
            .select_egress(None, grant.peer)
            .map(|r| r.iface)
            .or_else(|| {
                st.engine
                    .router
                    .primary_interface()
                    .filter(|i| i.is_routable())
                    .map(|i| i.id)
            })
    } else if web {
        st.engine
            .router
            .interfaces()
            .iter()
            .filter(|i| {
                i.is_routable() && i.ipv4.is_some_and(|l| l.has_gateway() && l.dns != [0; 4])
            })
            .min_by_key(|i| (i.priority, i.id))
            .map(|i| i.id)
    } else {
        st.engine
            .router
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

fn bind_slot(
    st: &mut NetStack,
    id: Binding,
    web: bool,
    extra: Option<Ports>,
    vr_grant: Option<VrPeerGrant>,
    index: usize,
) -> Option<GuestNetSlot> {
    let (selected_iface, cur_link) = select_egress_link(st, web, vr_grant)?;
    let lease = st
        .engine
        .router
        .interface(selected_iface)
        .and_then(|i| i.ipv4)?;
    if web {
        for hop in [cur_link.gateway, lease.next_hop(cur_link.dns)] {
            let known = st
                .engine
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
            .engine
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
    )?;
    Some(GuestNetSlot::Bound {
        id,
        iface: selected_iface,
        router: Box::new(router),
        vr_grant,
        talk: Talk::default(),
    })
}

/// Returns `true` when host networking currently has a routable interface satisfying
/// the requested guest grants, or has a physical link up awaiting DHCP so the guest VM
/// can boot/restore in parallel without stalling on DHCP.
pub fn can_open(web: bool, vr_grant: Option<VrPeerGrant>) -> bool {
    if is_airgap() || !is_ready() {
        return false;
    }
    let guard = NET_STATE.lock();
    let Some(st) = guard.as_ref() else {
        return false;
    };
    select_egress_link(st, web, vr_grant).is_some()
        || st.engine.router.interfaces().iter().any(|i| i.link_up)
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
        let mut routers = active();
        if routers.iter().flatten().any(|slot| slot.id() == id) {
            return Err("duplicate guest network lease".into());
        }
        if let Some(grant) = vr_grant
            && routers
                .iter()
                .flatten()
                .filter_map(GuestNetSlot::vr_grant)
                .any(|existing| vr_grants_conflict(existing, grant))
        {
            return Err("conflicting VR streaming port grant already active".into());
        }
        let index = routers
            .iter()
            .position(Option::is_none)
            .ok_or("no free network slot")?;
        let hidden = crate::live_window::is_hidden(id.surface);
        if !hidden && let Some(bound) = bind_slot(st, id, web, extra, vr_grant, index) {
            set_slot(&mut routers[index], Some(bound));
            return Ok(Self(id));
        }
        // Physical link is already up while DHCP is completing: admit a pending lease so
        // Chrome / autostart VMs boot in parallel with DHCP and bind on the first packet.
        if hidden || st.engine.router.interfaces().iter().any(|i| i.link_up) {
            set_slot(
                &mut routers[index],
                Some(GuestNetSlot::Pending {
                    id,
                    web,
                    extra,
                    vr_grant,
                    slot_idx: index,
                    asked: false,
                }),
            );
            return Ok(Self(id));
        }
        Err("Missing network configuration".into())
    }

    /// Returns the guest binding owned by this lease.
    pub const fn binding(&self) -> Binding {
        self.0
    }

    /// Clears active NAT flows and queued RX replies on this lease without releasing the slot
    /// or disturbing sibling guests (used across in-place guest warm resets).
    pub fn reset_session(&self) {
        reset_session(self.0);
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(slot) = active()
            .iter_mut()
            .find(|s| s.as_ref().is_some_and(|slot| slot.id() == self.0))
        {
            set_slot(slot, None);
        }
    }
}

/// Clears active NAT flows and queued RX replies for `id` while keeping its slot reserved.
pub fn reset_session(id: Binding) {
    let mut routers = active();
    if let Some(Some(GuestNetSlot::Bound { router, .. })) = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|slot| slot.id() == id))
    {
        router.reset_session();
    }
}

pub fn status(id: Binding) -> String {
    let snap = {
        let slot = active();
        match slot.iter().flatten().find(|entry| entry.id() == id) {
            Some(GuestNetSlot::Bound { router: r, .. }) => {
                GuestNetStatusSnapshot::Bound(GuestNetCounters {
                    sent: r.sent,
                    received: r.received,
                    denied: r.denied,
                    dropped: r.dropped,
                    peak_queued: r.high_water,
                })
            }
            Some(GuestNetSlot::Pending { .. }) => GuestNetStatusSnapshot::Pending,
            None => GuestNetStatusSnapshot::Missing,
        }
    };
    let mut out = String::with_capacity(160);
    write_guest_net_status_json_into(snap, &mut out);
    out
}

/// Returns `true` when this guest runs with the network permission.
pub fn has_web(id: Binding) -> bool {
    active().iter().flatten().any(|slot| match slot {
        GuestNetSlot::Bound {
            id: owner, router, ..
        } => *owner == id && router.has_web(),
        GuestNetSlot::Pending { id: owner, web, .. } => *owner == id && *web,
    })
}

pub fn readable(id: Binding) -> bool {
    if BOUND_SLOTS.load(Ordering::Acquire) == 0 {
        return false;
    }
    active().iter().flatten().any(|entry| {
        matches!(entry, GuestNetSlot::Bound { id: owner, router, .. } if *owner == id && router.readable())
    })
}

pub(super) fn incoming(st: &NetStack, iface: IfaceId, packet: &[u8]) -> bool {
    if is_airgap() || BOUND_SLOTS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let now_ns = cpu::now_nanos();
    let now = now_ns / 1_000_000_000;
    let cur = link_for(st, iface);
    let mut routers = active();
    for slot in routers.iter_mut() {
        let Some(GuestNetSlot::Bound {
            id,
            iface: slot_iface,
            router,
            talk,
            ..
        }) = slot.as_mut()
        else {
            continue;
        };
        if *slot_iface != iface {
            continue;
        }
        if cur != Some(router.link) {
            set_slot(slot, None);
        } else if router.incoming(packet, now) {
            talk.packet(now_ns);
            let id = *id;
            drop(routers);
            crate::svm_uefi::wake_for(id);
            return true;
        }
    }
    false
}

/// When this guest looks at the network card again although nobody wakes it, see [`Talk`].
pub fn next_look_ns(id: Binding, now_ns: u64) -> Option<u64> {
    if BOUND_SLOTS.load(Ordering::Acquire) == 0 {
        return None;
    }
    active().iter().flatten().find_map(|slot| match slot {
        GuestNetSlot::Bound {
            id: owner, talk, ..
        } if *owner == id => talk.next_look_ns(now_ns),
        _ => None,
    })
}

/// Returns `true` when at least one guest network lease has bound a host interface and may
/// receive inbound packets.
#[inline]
pub fn has_bound_slots() -> bool {
    BOUND_SLOTS.load(Ordering::Acquire) > 0
}

enum PopPacket {
    Delivered(usize),
    EmptyBound,
    Pending,
    Missing,
}

fn pop_packet_status(id: Binding, st: Option<&NetStack>, page: &mut [u8]) -> PopPacket {
    let mut routers = active();
    let Some(slot) = routers
        .iter_mut()
        .find(|s| s.as_ref().is_some_and(|entry| entry.id() == id))
    else {
        return PopPacket::Missing;
    };
    match slot.as_mut() {
        None => PopPacket::Missing,
        Some(GuestNetSlot::Pending { .. }) => PopPacket::Pending,
        Some(GuestNetSlot::Bound {
            iface: slot_iface,
            router: r,
            ..
        }) => {
            if let Some(st) = st
                && link_for(st, *slot_iface) != Some(r.link)
            {
                set_slot(slot, None);
                return PopPacket::Missing;
            }
            match r.pop() {
                Some(packet) => match page.get_mut(..packet.len()) {
                    Some(dst) => {
                        dst.copy_from_slice(&packet);
                        PopPacket::Delivered(packet.len())
                    }
                    None => PopPacket::Missing,
                },
                None => PopPacket::EmptyBound,
            }
        }
    }
}

fn pop_packet(id: Binding, st: Option<&NetStack>, page: &mut [u8]) -> Option<usize> {
    match pop_packet_status(id, st, page) {
        PopPacket::Delivered(n) => Some(n),
        PopPacket::EmptyBound | PopPacket::Pending => Some(0),
        PopPacket::Missing => None,
    }
}

/// The program of this hidden guest waits for an answer from the network.
pub fn has_asked(surface: u64) -> bool {
    active().iter().flatten().any(|slot| {
        matches!(slot, GuestNetSlot::Pending { id, asked: true, .. } if id.surface == surface)
    })
}

// Safe to call directly from BSP or dedicated SMP AP cores. Lock order is always
// `NET_STATE` -> `ACTIVE` so cross-core RX/TX never deadlocks with `net::poll()`.
// A full NIC queue or an unresolved link-layer address drops one packet; Linux retries.
pub fn transfer(id: Binding, page: &mut [u8], send: bool) -> Option<usize> {
    if is_airgap() || !is_ready() {
        return None;
    }
    if !send {
        // Fast path: pop an already-queued RX packet without contending on `NET_STATE`, and
        // never poll host NICs/Wi-Fi for an unbound (`Pending`) guest that cannot receive packets.
        match pop_packet_status(id, None, page) {
            PopPacket::Delivered(n) => return Some(n),
            PopPacket::Pending => return Some(0),
            PopPacket::Missing => return None,
            PopPacket::EmptyBound => {}
        }
        // Bound queue was empty: opportunistically drain fresh NIC RX frames directly on this core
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
        .find(|s| s.as_ref().is_some_and(|entry| entry.id() == id))?;
    if let Some(GuestNetSlot::Pending {
        id,
        web,
        extra,
        vr_grant,
        slot_idx,
        asked,
    }) = slot.as_mut()
    {
        // Nobody opened this program yet, so its packets go nowhere.
        if crate::live_window::is_hidden(id.surface) {
            *asked |= cranos_runtime::guest_net::wants_answer(page);
            return Some(0);
        }
        if let Some(bound) = bind_slot(st, *id, *web, *extra, *vr_grant, *slot_idx) {
            set_slot(slot, Some(bound));
        } else {
            return Some(0);
        }
    }
    let Some(GuestNetSlot::Bound {
        iface: slot_iface,
        router: r,
        talk,
        ..
    }) = slot.as_mut()
    else {
        return Some(0);
    };
    let bound_iface = *slot_iface;
    if link_for(st, bound_iface) != Some(r.link) {
        set_slot(slot, None);
        return None;
    }
    let now_ns = cpu::now_nanos();
    let Some(dst) = r.outgoing(page, now_ns / 1_000_000_000) else {
        return Some(0);
    };
    talk.packet(now_ns);
    if let Some(route) = st.engine.router.select_egress(Some(bound_iface), dst) {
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
