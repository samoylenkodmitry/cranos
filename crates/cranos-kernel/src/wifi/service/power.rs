use core::sync::atomic::Ordering;

use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};
use cranos_runtime::wifi::s3::WifiS3ResumeDecision;

use crate::kprintln;

use super::init::{begin_init, step_init};
use super::types::{
    WIFI_AIRGAP_BLOCKED, WIFI_DATA_PORT_OPEN, WIFI_DMA_SHUTDOWN, WIFI_INIT, WIFI_LINK_EPOCH,
    WIFI_NET_REGISTERED, WIFI_S3_RESUME_ACTIVE, WIFI_S3_RESUME_PROGRESSED, WIFI_S3_STATE,
    WIFI_S3_STORE, WIFI_STATE, WIFI_STOPPED, WIFI_UI_REV,
};

/// Quiesces Intel AX200 DMA, masks RX MSI interrupts, and preserves the active connection
/// profile and saved profile store so [`resume_after_s3`] can restore Wi-Fi non-blockingly.
pub fn suspend_for_s3() {
    let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
    let was_stopped = WIFI_STOPPED.swap(true, Ordering::AcqRel);
    WIFI_DATA_PORT_OPEN.store(false, Ordering::Release);
    WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
    WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);

    let mut had_ready_or_init = false;
    let mut active_profile: Option<WifiProfile> = None;
    let mut pending_autoconnect = false;
    let mut saved_store: Option<WifiProfileStore> = None;
    let mut quiesced = false;

    if let Some(mut svc) = WIFI_STATE.lock().take() {
        had_ready_or_init = true;
        active_profile = svc.ctrl.target_profile().cloned();
        pending_autoconnect = svc.pending_autoconnect;
        saved_store = Some(svc.store);
        if !WIFI_DMA_SHUTDOWN.swap(true, Ordering::AcqRel) {
            svc.ctrl.hw_mut().teardown_bss();
            svc.ctrl.hw_mut().suspend_rx_irq();
            svc.ctrl.hw_mut().shutdown_dma();
        }
        quiesced = true;
    }

    if let Some(mut init) = WIFI_INIT.lock().take() {
        had_ready_or_init = true;
        if !quiesced
            && let Some(mut hw) = init.ops.hw.take()
            && !WIFI_DMA_SHUTDOWN.swap(true, Ordering::AcqRel)
        {
            hw.suspend_rx_irq();
            hw.shutdown_dma();
        }
    }

    if !had_ready_or_init && !was_stopped && WIFI_NET_REGISTERED.load(Ordering::Acquire) {
        had_ready_or_init = true;
    }

    if let Some(store) = saved_store {
        *WIFI_S3_STORE.lock() = Some(store);
    }

    WIFI_S3_STATE.lock().on_suspend(
        had_ready_or_init,
        airgap,
        active_profile,
        pending_autoconnect,
    );
    WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
    WIFI_UI_REV.fetch_add(1, Ordering::Release);
}

/// Kicks off non-blocking Intel AX200 Wi-Fi re-initialization after ACPI S3 resume so firmware
/// reload, PCI MSI restoration, and saved/active profile reconnection finish incrementally via
/// [`super::poll_tick`] without delaying desktop interactivity.
pub fn resume_after_s3(pml4_phys: u64) -> bool {
    let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
    match WIFI_S3_STATE.lock().begin_resume(airgap) {
        WifiS3ResumeDecision::SkipAirgap | WifiS3ResumeDecision::SkipNoPriorHardware => {
            WIFI_STOPPED.store(false, Ordering::Release);
            WIFI_DMA_SHUTDOWN.store(false, Ordering::Release);
            WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
            WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
            WIFI_UI_REV.fetch_add(1, Ordering::Release);
            false
        }
        WifiS3ResumeDecision::StartNonBlockingInit => {
            kprintln!("[wifi] Starting non-blocking Intel AX200 S3 resume");
            WIFI_S3_RESUME_ACTIVE.store(true, Ordering::Release);
            let done_immediately = begin_init(pml4_phys, false);
            if done_immediately {
                WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
                WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
                WIFI_S3_STATE.lock().on_resume_failed();
                WIFI_UI_REV.fetch_add(1, Ordering::Release);
                false
            } else {
                let _ = step_init(true, false);
                WIFI_UI_REV.fetch_add(1, Ordering::Release);
                true
            }
        }
    }
}

/// Single idempotent, bounded, non-blocking shutdown path for AX200 DMA quiesce.
/// Marks the Wi-Fi device stopped first so `poll_tick` and `Ax200NetDevice` can never touch
/// hardware afterward, and uses `try_lock` so a panic/fault reboot can never deadlock.
pub fn shutdown_for_reboot() {
    WIFI_STOPPED.store(true, Ordering::Release);
    WIFI_DATA_PORT_OPEN.store(false, Ordering::Release);
    WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
    WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
    if let Some(mut s3) = WIFI_S3_STATE.try_lock() {
        s3.on_reboot_shutdown();
    }
    if let Some(mut store) = WIFI_S3_STORE.try_lock() {
        *store = None;
    }
    if WIFI_DMA_SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    let mut quiesced = false;
    if let Some(mut guard) = WIFI_STATE.try_lock()
        && let Some(mut svc) = guard.take()
    {
        if !WIFI_DMA_SHUTDOWN.swap(true, Ordering::AcqRel) {
            svc.ctrl.hw_mut().teardown_bss();
            svc.ctrl.hw_mut().shutdown_dma();
        }
        quiesced = true;
    }
    if !quiesced
        && let Some(mut guard) = WIFI_INIT.try_lock()
        && let Some(mut init) = guard.take()
        && let Some(mut hw) = init.ops.hw.take()
        && !WIFI_DMA_SHUTDOWN.swap(true, Ordering::AcqRel)
    {
        hw.shutdown_dma();
    }
}
