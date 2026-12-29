use crate::sync::SpinMutex;
use crate::{fat32, nvme};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, Ordering};
use core::task::{Context, Waker};
use cranos_boot_info::slots::*;
use std::sync::OnceLock;

const TURN_NS: u64 = 50_000;

type SlotFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

pub(super) struct Boot {
    pub(super) slot: u8,
    pub(super) update: Option<BootUpdate>,
    esp_guid: [u8; 16],
    hibernate_location: Option<HibernateLocation>,
}

struct SlotWorker {
    current: Option<SlotFuture>,
    queue: VecDeque<SlotFuture>,
}

impl SlotWorker {
    const fn new() -> Self {
        Self {
            current: None,
            queue: VecDeque::new(),
        }
    }
}

pub(super) static BOOT: OnceLock<Boot> = OnceLock::new();
pub(super) static HEALTH: OnceLock<BootUpdate> = OnceLock::new();
pub(super) static INVALIDATED: AtomicBool = AtomicBool::new(false);
static WORKER: SpinMutex<SlotWorker> = SpinMutex::new(SlotWorker::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn init(slot: u8, _watchdog: u32, extended: Option<&BootInfoV2>) {
    let _ = BOOT.set(Boot {
        slot,
        update: extended.map(|b| b.update),
        esp_guid: extended.map_or([0; 16], |b| b.esp_guid),
        hibernate_location: extended.map(|b| b.hibernate_location),
    });
}

/// Returns the text of the EFI variable that names the place of a sleeping Linux system.
pub fn hibernate_location() -> Option<&'static str> {
    BOOT.get()?.hibernate_location.as_ref()?.text()
}

pub fn active_slot_label() -> &'static str {
    match BOOT.get().map(|b| b.slot) {
        Some(CANDIDATE) => "B",
        Some(STABLE) => "Stable",
        Some(cranos_boot_info::CANDIDATE_GUEST_SLOT) => "GUEST",
        _ => "A",
    }
}

pub fn record_health() {
    if let Some(b) = BOOT.get()
        && b.slot == CANDIDATE
        && let Some(update) = b.update
        && update.trial_boot == 1
    {
        let _ = HEALTH.set(update);
    }
}

pub(super) fn esp() -> Option<usize> {
    fat32::mounted_esp(BOOT.get()?.esp_guid)
}

pub fn mounted() -> bool {
    esp().is_some()
}

/// True while a background slot status query, kernel staging, promotion, or clear is active.
pub fn is_busy() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn enqueue_async(work: impl Future<Output = ()> + Send + 'static) {
    let mut w = WORKER.lock();
    w.queue.push_back(Box::pin(work));
    ACTIVE.store(true, Ordering::Release);
}

/// Advances the active asynchronous slot job without blocking Core 0. Returns true while work remains.
pub fn poll() -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let mut fut = {
        let mut w = WORKER.lock();
        if w.current.is_none() {
            w.current = w.queue.pop_front();
        }
        match w.current.take() {
            Some(f) => f,
            None => {
                ACTIVE.store(false, Ordering::Release);
                return false;
            }
        }
    };
    ACTIVE.store(true, Ordering::Release);
    let ready = if fat32::is_saving() {
        fut.as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_ready()
    } else {
        nvme::poll_for(&mut fut, TURN_NS).is_ready()
    };
    let mut w = WORKER.lock();
    if !ready {
        w.current = Some(fut);
    }
    let still_busy = w.current.is_some() || !w.queue.is_empty();
    ACTIVE.store(still_busy, Ordering::Release);
    still_busy
}
