use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use super::super::leases::service_port_ready;
use super::hints::{
    GUEST_HINTS_OVERFLOW, GUEST_NVENC_READY_GENS, GUEST_VENUS_READY_GENS, GUEST_VR_BUS_READY_GENS,
    PENDING_FB_UPDATES_HINT, SERVICE_HC_ACTIVE, SERVICE_HC_WAKE_ARMED, SERVICE_TX_HINT,
};
use super::service::MAX_VENUS_CLIENTS;

static SERVICE_DEDICATED_AP: AtomicBool = AtomicBool::new(false);
static SERVICE_WAKE_APIC: AtomicU32 = AtomicU32::new(u32::MAX);
static SERVICE_POLLING: AtomicBool = AtomicBool::new(false);
static SERVICE_IPI_SKIPPED: AtomicU64 = AtomicU64::new(0);

struct SmpClientSlot {
    wake_apic: AtomicU32,
    grant: AtomicU64,
    polling: AtomicBool,
}

impl SmpClientSlot {
    fn new() -> Self {
        Self {
            wake_apic: AtomicU32::new(u32::MAX),
            grant: AtomicU64::new(0),
            polling: AtomicBool::new(false),
        }
    }
}

static SMP_CLIENTS: crate::svm_smp::ChunkedSlab<
    SmpClientSlot,
    { cranos_runtime::guest_memory::SLOT_CHUNK_SIZE },
    { cranos_runtime::guest_memory::MAX_SLOT_CHUNKS },
> = crate::svm_smp::ChunkedSlab::new();

/// Registers or clears the physical APIC ID (and optional Venus client generation) of an SMP
/// guest's vCPU 0 for `slot_idx` so `gpu_service` wakes only clients with ready replies.
pub fn set_smp_client_wake_apic(slot_idx: usize, apic_id: Option<u32>) {
    set_smp_client_wake_target(slot_idx, apic_id, 0);
}

pub fn set_smp_client_wake_target(slot_idx: usize, apic_id: Option<u32>, client_gen: u64) {
    if apic_id.is_none() {
        let Some(slot) = SMP_CLIENTS.get(slot_idx) else {
            return;
        };
        slot.polling.store(false, Ordering::Release);
        slot.grant.store(0, Ordering::Release);
        slot.wake_apic.store(u32::MAX, Ordering::Release);
        return;
    }
    let Some(slot) = SMP_CLIENTS.get_or_init(slot_idx, SmpClientSlot::new) else {
        return;
    };
    slot.grant.store(client_gen, Ordering::Release);
    slot.wake_apic
        .store(apic_id.unwrap_or(u32::MAX), Ordering::Release);
}

/// Announces whether SMP app `slot_idx`'s vCPU 0 is currently halt-polling lock-free hints.
#[inline]
pub fn set_smp_client_polling(slot_idx: usize, polling: bool) {
    let Some(slot) = SMP_CLIENTS.get(slot_idx) else {
        return;
    };
    slot.polling.store(
        polling,
        if polling {
            Ordering::Release
        } else {
            Ordering::SeqCst
        },
    );
}

#[inline]
pub(in crate::gpu_bridge) fn has_any_smp_client_apic() -> bool {
    SMP_CLIENTS
        .find_allocated(|_, slot| slot.wake_apic.load(Ordering::Acquire) != u32::MAX)
        .is_some()
}

#[inline]
fn slot_has_ready_reply_hint(client_gen: u64) -> bool {
    if client_gen == 0 || GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return true;
    }
    for i in 0..MAX_VENUS_CLIENTS {
        if GUEST_VENUS_READY_GENS[i].load(Ordering::SeqCst) == client_gen
            || GUEST_NVENC_READY_GENS[i].load(Ordering::SeqCst) == client_gen
            || GUEST_VR_BUS_READY_GENS[i].load(Ordering::SeqCst) == client_gen
        {
            return true;
        }
    }
    false
}

#[inline]
fn wake_smp_client_slot(i: usize, slot: &SmpClientSlot, apic: u32) {
    if slot.polling.load(Ordering::SeqCst) {
        crate::svm_smp::record_ipi_skipped();
    } else if !crate::svm_smp::wake_app_vcpu0(i) {
        crate::smp::wake_ap(apic);
    }
}

// Wakes ONLY SMP Venus containers whose client generation currently has ready completions/replies,
// eliminating cross-container broadcast IPI storms when multiple Linux containers run concurrently.
#[inline]
pub(in crate::gpu_bridge) fn notify_smp_clients_with_ready_work() {
    SMP_CLIENTS.for_each_allocated(|i, slot| {
        let apic = slot.wake_apic.load(Ordering::Acquire);
        if apic != u32::MAX {
            let cgen = slot.grant.load(Ordering::Acquire);
            if slot_has_ready_reply_hint(cgen) {
                wake_smp_client_slot(i, slot, apic);
            }
        }
    });
}

#[inline]
fn notify_smp_client_reply_ready() {
    SMP_CLIENTS.for_each_allocated(|i, slot| {
        let apic = slot.wake_apic.load(Ordering::Acquire);
        if apic != u32::MAX {
            wake_smp_client_slot(i, slot, apic);
        }
    });
}

/// Immediately wakes a halted SMP app guest's vCPU 0 (for example when fresh mouse/keyboard
/// input or a live open-file inbox item arrives from the host desktop).
#[inline]
pub fn wake_smp_client_vcpu() {
    notify_smp_client_reply_ready();
}

pub fn set_service_dedicated_ap(active: bool) {
    if !active {
        SERVICE_POLLING.store(false, Ordering::Release);
        SERVICE_WAKE_APIC.store(u32::MAX, Ordering::Release);
    }
    SERVICE_DEDICATED_AP.store(active, Ordering::Release);
}

/// Registers or clears the physical APIC ID of an SMP `gpu_service` micro-VM's vCPU 0 so app
/// guests wake it directly via IPI when Venus/NVENC requests arrive.
pub fn set_service_wake_apic(apic_id: Option<u32>) {
    if apic_id.is_none() {
        SERVICE_POLLING.store(false, Ordering::Release);
    }
    SERVICE_WAKE_APIC.store(apic_id.unwrap_or(u32::MAX), Ordering::Release);
}

pub fn has_pending_fb_updates() -> bool {
    PENDING_FB_UPDATES_HINT.load(Ordering::Acquire)
}

pub fn is_service_dedicated_ap() -> bool {
    SERVICE_DEDICATED_AP.load(Ordering::Acquire)
}

/// Announces whether the dedicated GPU-service AP is currently halt-polling lock-free hints.
#[inline]
pub fn set_service_polling(polling: bool) {
    SERVICE_POLLING.store(
        polling,
        if polling {
            Ordering::Release
        } else {
            Ordering::SeqCst
        },
    );
}

pub fn reset_service_ipi_skipped() {
    SERVICE_IPI_SKIPPED.store(0, Ordering::Relaxed);
}

pub fn service_ipi_skipped() -> u64 {
    SERVICE_IPI_SKIPPED.load(Ordering::Relaxed)
}

#[inline]
pub(in crate::gpu_bridge) fn notify_service_tx_ready() {
    if is_service_dedicated_ap() {
        if SERVICE_HC_ACTIVE.load(Ordering::Acquire)
            && !SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst)
        {
            SERVICE_IPI_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if SERVICE_POLLING.load(Ordering::SeqCst) {
            SERVICE_IPI_SKIPPED.fetch_add(1, Ordering::Relaxed);
        } else {
            let apic = SERVICE_WAKE_APIC.load(Ordering::Acquire);
            if apic != u32::MAX {
                crate::smp::wake_ap(apic);
            } else {
                crate::smp::wake_dedicated_ap();
            }
        }
    }
}

/// Switches the active GPU-service VM onto the direct `VMMCALL` control data plane.
#[inline]
pub fn enable_service_hypercall() {
    SERVICE_HC_ACTIVE.store(true, Ordering::Release);
}

/// Returns `true` while the active GPU-service VM transfers frames via direct `VMMCALL`.
#[inline]
pub fn is_service_hypercall_active() -> bool {
    SERVICE_HC_ACTIVE.load(Ordering::Acquire)
}

/// Arms the one-shot `/dev/hvc0` wakeup ping before `cranos_gpu_service` sleeps in `poll()`.
/// Returns `true` if armed cleanly, or `false` if host->service bytes are already ready.
pub fn arm_service_hypercall_wake() -> bool {
    if service_port_ready() {
        return false;
    }
    SERVICE_HC_WAKE_ARMED.store(true, Ordering::SeqCst);
    if service_port_ready() {
        SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
        return false;
    }
    true
}

/// Returns `true` when `cranos_gpu_service` armed an idle wake and host->service work is ready.
#[inline]
pub fn has_service_hypercall_wake() -> bool {
    SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst) && service_port_ready()
}

/// Clears the armed `/dev/hvc0` wakeup ping once the wake byte is queued into RX queue 0.
#[inline]
pub fn clear_service_hypercall_wake() {
    SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
}

/// Returns `true` when `gpu_service` vCPU 0 should wake from `HLT` for host->service TX.
#[inline]
pub fn service_vcpu0_needs_wake() -> bool {
    if SERVICE_HC_ACTIVE.load(Ordering::Acquire) {
        SERVICE_HC_WAKE_ARMED.load(Ordering::SeqCst) && SERVICE_TX_HINT.load(Ordering::SeqCst)
    } else {
        SERVICE_TX_HINT.load(Ordering::SeqCst)
    }
}
