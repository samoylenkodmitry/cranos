use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::venus_bridge::VenusBridge;

use crate::sync::{SpinMutex, SpinMutexGuard};

use super::service::{MAX_VENUS_CLIENTS, ServiceState, VenusGuestInfo};

static GPU_SERVICE: SpinMutex<ServiceState> = SpinMutex::new(ServiceState::Idle);
pub(in crate::gpu_bridge) static LAST_RENDERER_DRAIN: SpinMutex<&'static str> =
    SpinMutex::new("none");
pub(super) static PENDING_FB_UPDATES_HINT: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_READY_HINT: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_TX_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static SERVICE_HC_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_HC_WAKE_ARMED: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_WAITING_FENCES_HINT: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_STOPPING_HINT: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_ACTIVE_CLIENTS_HINT: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static SERVICE_VENUS_CLIENT_COUNT: AtomicUsize = AtomicUsize::new(0);
static SERVICE_GEN_HINT: AtomicU64 = AtomicU64::new(0);
pub(super) static GUEST_VENUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(in crate::gpu_bridge) static GUEST_NVENC_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(in crate::gpu_bridge) static GUEST_VR_BUS_READY_GENS: [AtomicU64; MAX_VENUS_CLIENTS] =
    [const { AtomicU64::new(0) }; MAX_VENUS_CLIENTS];
pub(in crate::gpu_bridge) static VR_BUS_CLIENT_COUNT: AtomicU32 = AtomicU32::new(0);
pub(in crate::gpu_bridge) static GUEST_HINTS_OVERFLOW: AtomicBool = AtomicBool::new(false);
pub(in crate::gpu_bridge) static FENCE_POLL_QUIET_UNTIL_NS: AtomicU64 = AtomicU64::new(0);
pub(in crate::gpu_bridge) static HOST_SLOT_ACTIVE_WRITERS: AtomicU32 = AtomicU32::new(0);

// Write guard over [`GPU_SERVICE`] that unconditionally refreshes all lock-free atomic hints
// under the spinlock before releasing it, preventing hint drift by construction.
pub(in crate::gpu_bridge) struct ServiceWriteGuard(SpinMutexGuard<'static, ServiceState>);

impl Deref for ServiceWriteGuard {
    type Target = ServiceState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for ServiceWriteGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ServiceWriteGuard {
    #[inline]
    fn drop(&mut self) {
        sync_atomic_hints(&self.0);
    }
}

#[inline]
fn store_u64_if_changed(atom: &AtomicU64, val: u64, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

#[inline]
fn store_bool_if_changed(atom: &AtomicBool, val: bool, ord: Ordering) {
    if atom.load(Ordering::Relaxed) != val {
        atom.store(val, ord);
    }
}

fn sync_atomic_hints(state: &ServiceState) {
    match state {
        ServiceState::Idle => {
            for i in 0..MAX_VENUS_CLIENTS {
                store_u64_if_changed(&GUEST_VENUS_READY_GENS[i], 0, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_NVENC_READY_GENS[i], 0, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_VR_BUS_READY_GENS[i], 0, Ordering::SeqCst);
            }
            VR_BUS_CLIENT_COUNT.store(0, Ordering::Release);
            store_u64_if_changed(&SERVICE_GEN_HINT, 0, Ordering::Release);
            store_bool_if_changed(&GUEST_HINTS_OVERFLOW, false, Ordering::Release);
            store_u64_if_changed(&FENCE_POLL_QUIET_UNTIL_NS, 0, Ordering::Release);
            store_bool_if_changed(&SERVICE_READY_HINT, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_WAITING_FENCES_HINT, false, Ordering::Release);
            store_bool_if_changed(&PENDING_FB_UPDATES_HINT, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_HC_ACTIVE, false, Ordering::Release);
            store_bool_if_changed(&SERVICE_HC_WAKE_ARMED, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_TX_HINT, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_STOPPING_HINT, false, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_ACTIVE_CLIENTS_HINT, false, Ordering::Release);
            SERVICE_VENUS_CLIENT_COUNT.store(0, Ordering::Release);
        }
        ServiceState::Active(svc) => {
            let ready = svc.service_vm_alive
                && svc
                    .bridge
                    .as_ref()
                    .is_some_and(VenusBridge::is_service_ready);
            let has_tx = !svc.service_tx_buf.is_empty()
                || svc.card_link.pending_message()
                || svc.host_nvenc.has_service_tx()
                || svc.nvenc.has_service_tx()
                || svc.telemetry.has_tx()
                || svc.bridge.as_ref().is_some_and(VenusBridge::has_service_tx);
            let waiting_fences = svc.service_vm_alive
                && !svc.stopping
                && svc
                    .bridge
                    .as_ref()
                    .is_some_and(VenusBridge::has_waiting_fences);
            let sgen = svc
                .client_slots
                .iter()
                .flatten()
                .next()
                .map_or(0, |g| g.service_generation);
            if sgen != 0 {
                store_u64_if_changed(&SERVICE_GEN_HINT, sgen, Ordering::Release);
            }
            for i in 0..MAX_VENUS_CLIENTS {
                let (vgen, ngen, bgen) = match svc.client_slots[i] {
                    Some(g) => (
                        if svc
                            .bridge
                            .as_ref()
                            .is_some_and(|b| b.has_guest_ready_completions(g))
                        {
                            g.client_generation
                        } else {
                            0
                        },
                        if svc.nvenc.has_guest_tx(g) {
                            g.client_generation
                        } else {
                            0
                        },
                        if svc.vr_bus.has_guest_tx(g) {
                            g.client_generation
                        } else {
                            0
                        },
                    ),
                    None => (0, 0, 0),
                };
                store_u64_if_changed(&GUEST_VENUS_READY_GENS[i], vgen, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_NVENC_READY_GENS[i], ngen, Ordering::SeqCst);
                store_u64_if_changed(&GUEST_VR_BUS_READY_GENS[i], bgen, Ordering::SeqCst);
            }
            let vr_cnt = svc.vr_bus_peers.len() as u32;
            if VR_BUS_CLIENT_COUNT.load(Ordering::Relaxed) != vr_cnt {
                VR_BUS_CLIENT_COUNT.store(vr_cnt, Ordering::Release);
            }
            if sgen == 0 {
                store_u64_if_changed(&SERVICE_GEN_HINT, 0, Ordering::Release);
            }
            store_bool_if_changed(
                &GUEST_HINTS_OVERFLOW,
                svc.client_slots_overflow,
                Ordering::Release,
            );
            if ready && !SERVICE_READY_HINT.load(Ordering::Acquire) {
                // A program with the card could not be prepared before.
                crate::prepare::look_again();
            }
            store_bool_if_changed(&SERVICE_READY_HINT, ready, Ordering::Release);
            store_bool_if_changed(
                &SERVICE_WAITING_FENCES_HINT,
                waiting_fences,
                Ordering::Release,
            );
            store_bool_if_changed(
                &PENDING_FB_UPDATES_HINT,
                svc.pending_bar1_changed.is_some() || svc.pending_bar1_verify.is_some(),
                Ordering::Release,
            );
            store_bool_if_changed(&SERVICE_TX_HINT, has_tx, Ordering::SeqCst);
            store_bool_if_changed(&SERVICE_STOPPING_HINT, svc.stopping, Ordering::SeqCst);
            // A parked client asks for nothing, though its renderer worker still retains VRAM.
            let parked = svc.bridge.as_ref().map_or(0, VenusBridge::parked_count);
            let venus_clients = if svc.service_vm_alive && !svc.stopping {
                svc.bridge
                    .as_ref()
                    .map_or(0, VenusBridge::active_client_count)
            } else {
                0
            };
            SERVICE_VENUS_CLIENT_COUNT.store(venus_clients, Ordering::Release);
            store_bool_if_changed(
                &SERVICE_ACTIVE_CLIENTS_HINT,
                svc.service_vm_alive && !svc.stopping && svc.refcount > parked,
                Ordering::Release,
            );
        }
    }
}

#[inline]
pub(in crate::gpu_bridge) fn lock_state() -> ServiceWriteGuard {
    ServiceWriteGuard(GPU_SERVICE.lock())
}

#[inline]
pub(in crate::gpu_bridge) fn lock_state_ro() -> SpinMutexGuard<'static, ServiceState> {
    GPU_SERVICE.lock()
}

#[inline]
pub(in crate::gpu_bridge) fn guest_slot_ready(
    table: &[AtomicU64; MAX_VENUS_CLIENTS],
    grant: ClientGrant,
) -> bool {
    let want = grant.client_generation;
    if want == 0 {
        return false;
    }
    for slot in table {
        if slot.load(Ordering::SeqCst) == want {
            return SERVICE_GEN_HINT.load(Ordering::Acquire) == grant.service_generation;
        }
    }
    false
}

/// Returns `true` when `info.grant` has pending Venus completions, NVENC replies, or VR-bus bytes.
#[inline]
pub fn has_guest_work_for_grant(info: VenusGuestInfo) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_VENUS_READY_GENS, info.grant)
            || (info.nvenc && guest_slot_ready(&GUEST_NVENC_READY_GENS, info.grant))
            || (info.vrbus && guest_slot_ready(&GUEST_VR_BUS_READY_GENS, info.grant));
    }
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    let venus_ready = svc
        .bridge
        .as_ref()
        .is_some_and(|b| b.has_guest_ready_completions(info.grant));
    let nvenc_ready = info.nvenc && svc.nvenc.has_guest_tx(info.grant);
    let vrbus_ready = info.vrbus && svc.vr_bus.has_guest_tx(info.grant);
    venus_ready || nvenc_ready || vrbus_ready
}
