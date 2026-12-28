//! Keeps the card of a closed program for its next start. [`VenusBridge::park`] has the rules.
//!
//! The copy of the memory names the card with a token. A copy without its card is worthless, and so is
//! a card without its copy. [`step`] ends what has lost its other half.

use super::card_rpc::{close_client_actions, release_ref_locked};
use super::display::pop_guest_completion_into;
use super::leases::{AcquireGuard, VenusClientLease};
use super::state::{
    ActiveService, ServiceState, VENUS_SHM_BYTES, VENUS_SHM_GUEST_BASE, VenusGuestInfo, lock_state,
    lock_state_ro, notify_service_tx_ready,
};
use crate::npt::NptTable;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{Attach, CardToken, GuestNptAction, ParkedCard, VenusBridge};
use cranos_runtime::vm_snapshot::{SNAP_FLAG_CARD, SNAP_FLAG_EXIT_AFTER_CAPTURE};

const CHECK_NS: u64 = 250_000_000;
static HAS_PARKED: AtomicBool = AtomicBool::new(false);

fn read<T>(get: impl FnOnce(&ActiveService, &VenusBridge) -> T) -> Option<T> {
    match &*lock_state_ro() {
        ServiceState::Active(svc) if svc.service_vm_alive => {
            svc.bridge.as_ref().map(|b| get(svc, b))
        }
        _ => None,
    }
}

/// Returns true when the card of this guest can stay in the service after the end of the guest. The
/// encoder and the bus of a VR program end with their guest.
pub fn may_keep(guest: Binding) -> bool {
    read(|svc, _| {
        let own = svc
            .client_bindings
            .iter()
            .find(|(binding, _)| *binding == guest);
        own.is_some_and(|&(_, grant)| {
            !svc.stopping
                && !svc.nvenc.has_client(grant)
                && svc.vr_bus_peers.iter().all(|p| p.grant != grant)
        })
    })
    .unwrap_or(false)
}

/// Checks the flags of a guest that wants its copy now. A guest that leaves its card must end, and the
/// card must have nothing to do. See [`VenusBridge::is_quiet`].
pub fn may_copy(flags: u64, card: Option<VenusGuestInfo>) -> bool {
    let is_quiet = |card: VenusGuestInfo| read(|_, bridge| bridge.is_quiet(card.grant));
    flags & SNAP_FLAG_CARD == 0
        || flags & SNAP_FLAG_EXIT_AFTER_CAPTURE != 0 && card.and_then(is_quiet) == Some(true)
}

/// CranOS has made a copy of this guest. The guest does not run again, and the end of its lease leaves
/// the worker in the service.
pub fn expect(grant: ClientGrant, token: CardToken) {
    if let ServiceState::Active(svc) = &mut *lock_state() {
        svc.keeping.push((grant, token));
    }
}

pub(super) fn leave(grant: ClientGrant) -> (Vec<GuestNptAction>, bool) {
    let parked = match &mut *lock_state() {
        ServiceState::Active(svc) => {
            let order = svc.keeping.iter().position(|(own, _)| *own == grant);
            let token = order.map(|at| svc.keeping.swap_remove(at).1);
            token.zip(svc.bridge.as_mut()).map(|(token, bridge)| {
                let program = token.program.clone();
                let parked = bridge.park(grant, token, crate::cpu::now_nanos());
                if parked.is_ok() {
                    svc.client_bindings.retain(|&(_, own)| own != grant);
                    HAS_PARKED.store(true, Ordering::Release);
                }
                (program, parked)
            })
        }
        ServiceState::Idle => None,
    };
    match parked {
        Some((program, Ok(actions))) => {
            crate::kprintln!("[kept-card] parked '{program}' ({} blobs)", actions.len());
            notify_service_tx_ready();
            return (actions, true);
        }
        Some((program, Err(why))) => crate::kprintln!("[kept-card] '{program}' is lost: {why}"),
        None => {}
    }
    (close_client_actions(grant), false)
}

/// A program that starts from its copy has taken its card out of the park. The drop ends the worker.
pub struct TakenCard {
    guard: AcquireGuard,
    grant: ClientGrant,
}

/// Takes the card for the guest of this copy. The token does not work again.
pub fn take(guest: Binding, token: &CardToken) -> Result<TakenCard, String> {
    let (instance_id, grant) = match &mut *lock_state() {
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && !svc.stopping
                && !crate::fb::is_bar1_teardown_suspended() =>
        {
            let bridge = svc
                .bridge
                .as_mut()
                .ok_or_else(|| String::from("the graphics service has no bridge"))?;
            let grant = bridge.attach(token)?;
            HAS_PARKED.store(bridge.parked_count() > 0, Ordering::Release);
            svc.client_bindings.retain(|&(binding, _)| binding != guest);
            svc.client_bindings.push((guest, grant));
            (svc.instance_id, grant)
        }
        _ => return Err(String::from("the graphics service has ended")),
    };
    notify_service_tx_ready();
    Ok(TakenCard {
        guard: AcquireGuard {
            active: true,
            instance_id,
            grant: Some(grant),
        },
        grant,
    })
}

impl TakenCard {
    /// Waits for the pages of the card. A failed page gets a second chance, because the unsaved work of
    /// the program depends on it.
    pub async fn attach(mut self) -> Result<VenusClientLease, String> {
        let shm = ShmWindow::new(VENUS_SHM_GUEST_BASE, VENUS_SHM_BYTES)?;
        let mut second = false;
        loop {
            match read(|_, bridge| bridge.attach_state(self.grant)).unwrap_or(Attach::Failed) {
                Attach::Waiting => cranos_runtime::checkpoint().await,
                Attach::Ready => break,
                Attach::Failed if second => {
                    return Err(String::from(
                        "the graphics service did not give the card back",
                    ));
                }
                Attach::Failed => {
                    second = true;
                    if let ServiceState::Active(svc) = &mut *lock_state()
                        && let Some(bridge) = svc.bridge.as_mut()
                    {
                        bridge.attach_again(self.grant)?;
                    }
                    notify_service_tx_ready();
                }
            }
        }
        let instance_id = self.guard.instance_id;
        self.guard.disarm();
        Ok(VenusClientLease {
            grant: self.grant,
            instance_id,
            shm,
            nvenc: false,
            vrbus: false,
            kept: true,
            detached: false,
        })
    }
}

impl VenusClientLease {
    /// Gives a woken guest the pages of its card. The guest must not run before.
    pub fn map_kept_pages(&mut self, npt: &mut NptTable) -> Result<(), String> {
        if !self.kept {
            return Ok(());
        }
        while let Some((_, _, action)) = pop_guest_completion_into(self.grant, &mut []) {
            if let Some(GuestNptAction::Map(map_spans)) = action {
                npt.apply_diff(
                    &NptDiff {
                        unmap_guest_ranges: Vec::new(),
                        map_spans,
                    },
                    || {},
                )?;
            }
        }
        if let ServiceState::Active(svc) = &mut *lock_state()
            && let Some(bridge) = svc.bridge.as_mut()
        {
            bridge.attached(self.grant);
        }
        Ok(())
    }
}

/// Returns true when the parked card of this copy exists, or when the end of its guest parks it now.
pub fn holds(token: &CardToken) -> bool {
    read(|svc, bridge| bridge.holds(token) || svc.keeping.iter().any(|(_, own)| own == token))
        .unwrap_or(false)
}

pub fn has_parked() -> bool {
    HAS_PARKED.load(Ordering::Acquire)
}

/// Returns true while the local model has the card.
pub fn has_model() -> bool {
    read(|svc, _| svc.card_ref_held).unwrap_or(false)
}

/// The programs with a parked card, the longest wait first.
pub fn parked() -> Vec<ParkedCard> {
    if !has_parked() {
        return Vec::new();
    }
    read(|_, bridge| bridge.parked()).unwrap_or_default()
}

/// Returns true when this program has a parked card.
pub fn waits_for(program: &str) -> bool {
    if !has_parked() {
        return false;
    }
    parked().iter().any(|card| card.program == program)
}

/// Ends the worker of a closed program. Its token dies.
pub fn end(program: &str) {
    let ended = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if end_in(svc, program) {
                    let (_, should_reset) = release_ref_locked(svc);
                    if should_reset {
                        super::display::reset_drm_scanout_state();
                        *guard = ServiceState::Idle;
                    }
                    true
                } else {
                    false
                }
            }
            ServiceState::Idle => false,
        }
    };
    if ended {
        crate::kprintln!("[kept-card] ended '{program}'");
        notify_service_tx_ready();
    }
}

fn end_in(svc: &mut ActiveService, program: &str) -> bool {
    let Some(grant) = svc
        .bridge
        .as_mut()
        .and_then(|bridge| bridge.end_parked(program))
    else {
        return false;
    };
    for slot in &mut svc.client_slots {
        slot.take_if(|own| *own == grant);
    }
    HAS_PARKED.store(
        svc.bridge
            .as_ref()
            .is_some_and(|bridge| bridge.parked_count() > 0),
        Ordering::Release,
    );
    true
}

pub(super) fn service_ended(svc: &mut ActiveService) {
    svc.keeping.clear();
    let cards = svc
        .bridge
        .as_ref()
        .map(VenusBridge::parked)
        .unwrap_or_default();
    for card in cards {
        if end_in(svc, &card.program) {
            svc.refcount = svc.refcount.saturating_sub(1);
        }
    }
    HAS_PARKED.store(false, Ordering::Release);
}

/// Ends each card without a copy and deletes each copy without a card.
pub fn step() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::cpu::now_nanos();
    if now < NEXT.load(Ordering::Relaxed) {
        return;
    }
    NEXT.store(now + CHECK_NS, Ordering::Relaxed);
    if has_parked() {
        for card in parked() {
            if card.dead || !crate::vm_snapshot_host::has_copy(&card.program) {
                end(&card.program);
            }
        }
    }
    crate::vm_snapshot_host::drop_copies_without_card();
}
