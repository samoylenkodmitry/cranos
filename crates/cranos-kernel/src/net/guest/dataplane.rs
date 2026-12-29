use cranos_runtime::surface::Binding;

use super::super::{ETH_TYPE_IPV4, IfaceId, NET_STATE, NetStack, cpu, is_airgap, is_ready};
use super::slots::{GuestNetSlot, active, bind_slot, has_bound_slots, link_for, set_slot};

pub fn readable(id: Binding) -> bool {
    if !has_bound_slots() {
        return false;
    }
    active().iter().flatten().any(|entry| {
        matches!(entry, GuestNetSlot::Bound { id: owner, router, .. } if *owner == id && router.readable())
    })
}

pub(in super::super) fn incoming(st: &NetStack, iface: IfaceId, packet: &[u8]) -> bool {
    if is_airgap() || !has_bound_slots() {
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

/// When this guest looks at the network card again although nobody wakes it, see
/// [`cranos_runtime::guest_talk::Talk`].
pub fn next_look_ns(id: Binding, now_ns: u64) -> Option<u64> {
    if !has_bound_slots() {
        return None;
    }
    active().iter().flatten().find_map(|slot| match slot {
        GuestNetSlot::Bound {
            id: owner, talk, ..
        } if *owner == id => talk.next_look_ns(now_ns),
        _ => None,
    })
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
