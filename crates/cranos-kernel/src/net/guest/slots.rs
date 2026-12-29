use alloc::boxed::Box;
use core::sync::atomic::{AtomicUsize, Ordering};

use cranos_runtime::{
    guest_net::{Link, Ports, Router, VrPeerGrant},
    guest_talk::Talk,
    surface::Binding,
};

use crate::sync::{SpinMutex, SpinMutexGuard};

use super::super::{IfaceId, NetStack, cpu};

pub(super) enum GuestNetSlot {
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
    pub(super) fn id(&self) -> Binding {
        match self {
            Self::Bound { id, .. } | Self::Pending { id, .. } => *id,
        }
    }

    pub(super) fn vr_grant(&self) -> Option<VrPeerGrant> {
        match self {
            Self::Bound { vr_grant, .. } | Self::Pending { vr_grant, .. } => *vr_grant,
        }
    }
}

pub(super) type Routers = [Option<GuestNetSlot>; cranos_runtime::guest_memory::SLOTS];
static ACTIVE: SpinMutex<Routers> =
    SpinMutex::new([const { None }; cranos_runtime::guest_memory::SLOTS]);
static BOUND_SLOTS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn set_slot(slot: &mut Option<GuestNetSlot>, next: Option<GuestNetSlot>) {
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

pub(super) fn active() -> SpinMutexGuard<'static, Routers> {
    ACTIVE.lock()
}

/// Returns `true` when at least one guest network lease has bound a host interface and may
/// receive inbound packets.
#[inline]
pub fn has_bound_slots() -> bool {
    BOUND_SLOTS.load(Ordering::Acquire) > 0
}

pub(super) fn link_for(st: &NetStack, iface: IfaceId) -> Option<Link> {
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

pub(super) fn select_egress_link(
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

pub(super) fn bind_slot(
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
