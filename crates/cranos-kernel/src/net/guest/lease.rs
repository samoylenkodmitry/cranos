use cranos_runtime::{
    guest_net::{Ports, VrPeerGrant},
    kernel_naga_net_input_pal_hotpath::{
        GuestNetCounters, GuestNetStatusSnapshot, vr_grants_conflict,
        write_guest_net_status_json_into,
    },
    surface::Binding,
};

use super::super::{NET_STATE, is_airgap, is_ready};
use super::slots::{GuestNetSlot, active, bind_slot, select_egress_link, set_slot};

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
