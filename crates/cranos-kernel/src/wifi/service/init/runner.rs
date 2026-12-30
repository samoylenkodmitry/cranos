use core::sync::atomic::Ordering;

use cranos_runtime::wifi::init::{WifiInitOutcome, WifiInitScheduler};

use crate::wifi::ax200::Ax200PciProbe;
use crate::{cpu, kprintln};

use super::super::types::{
    WIFI_AIRGAP_BLOCKED, WIFI_DATA_PORT_OPEN, WIFI_DMA_SHUTDOWN, WIFI_INIT, WIFI_INIT_ERROR,
    WIFI_S3_RESUME_ACTIVE, WIFI_S3_RESUME_PROGRESSED, WIFI_S3_STATE, WIFI_STATE, WIFI_STOPPED,
    WIFI_UI_REV,
};
use super::ops::{KernelWifiInitOps, WifiInitState};
use super::publish::publish_ready_hw;

/// Discovers PCI Intel AX200 hardware and prepares incremental non-blocking startup.
/// Returns `true` immediately when Wi-Fi is airgapped, absent, or failed PCI validation.
pub fn begin_init(pml4_phys: u64, airgap_mode: bool) -> bool {
    WIFI_STOPPED.store(false, Ordering::Release);
    WIFI_DATA_PORT_OPEN.store(false, Ordering::Release);
    WIFI_DMA_SHUTDOWN.store(false, Ordering::Release);
    WIFI_AIRGAP_BLOCKED.store(false, Ordering::Release);
    *WIFI_INIT_ERROR.lock() = None;
    if airgap_mode {
        WIFI_AIRGAP_BLOCKED.store(true, Ordering::Release);
        kprintln!("[wifi] Airgap mode active — wireless hardware probe disabled");
        return true;
    }

    match Ax200PciProbe::probe(pml4_phys) {
        Ok(Some(probe)) => {
            *WIFI_INIT.lock() = Some(WifiInitState {
                scheduler: WifiInitScheduler::new(),
                ops: KernelWifiInitOps::new(probe),
            });
            false
        }
        Ok(None) => true,
        Err(err) => {
            kprintln!("[wifi] AX200 initialization failed: {err}");
            *WIFI_INIT_ERROR.lock() = Some(err);
            true
        }
    }
}

/// Advances non-blocking AX200 initialization by one tick.
pub fn step_init(volumes_ready: bool, blocking_settle: bool) -> WifiInitOutcome {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
        WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
        if let Some(mut init) = WIFI_INIT.lock().take()
            && let Some(mut hw) = init.ops.hw.take()
        {
            hw.shutdown_dma();
            WIFI_DMA_SHUTDOWN.store(true, Ordering::Release);
        }
        return WifiInitOutcome::Done { ready: false };
    }

    let now_ns = cpu::now_nanos();
    let (outcome, ready_hw) = {
        let mut guard = WIFI_INIT.lock();
        let Some(state) = guard.as_mut() else {
            WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
            WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
            return WifiInitOutcome::Done { ready: false };
        };
        let outcome = state.scheduler.step(now_ns, volumes_ready, &mut state.ops);
        match outcome {
            WifiInitOutcome::Done { ready: true } => {
                let hw = state.ops.hw.take();
                *guard = None;
                (outcome, hw)
            }
            WifiInitOutcome::Done { ready: false } => {
                *guard = None;
                (outcome, None)
            }
            WifiInitOutcome::Progressed | WifiInitOutcome::Waiting { .. } => (outcome, None),
        }
    };

    match outcome {
        WifiInitOutcome::Done { ready: true } => {
            WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
            WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
            let published = ready_hw.is_some_and(publish_ready_hw);
            if !published {
                WIFI_S3_STATE.lock().on_resume_failed();
                WIFI_UI_REV.fetch_add(1, Ordering::Release);
            }
            WifiInitOutcome::Done { ready: published }
        }
        WifiInitOutcome::Done { ready: false } => {
            WIFI_S3_RESUME_ACTIVE.store(false, Ordering::Release);
            WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
            WIFI_S3_STATE.lock().on_resume_failed();
            WIFI_UI_REV.fetch_add(1, Ordering::Release);
            outcome
        }
        WifiInitOutcome::Progressed => {
            if WIFI_S3_RESUME_ACTIVE.load(Ordering::Acquire) {
                WIFI_S3_RESUME_PROGRESSED.store(true, Ordering::Release);
            }
            outcome
        }
        WifiInitOutcome::Waiting {
            earliest_deadline_ns,
        } => {
            WIFI_S3_RESUME_PROGRESSED.store(false, Ordering::Release);
            if blocking_settle {
                let wait_us = earliest_deadline_ns
                    .map(|dl| dl.saturating_sub(now_ns) / 1000)
                    .unwrap_or(500)
                    .clamp(1, 500);
                cpu::busy_wait_us(wait_us);
            }
            outcome
        }
    }
}

pub(crate) fn wants_immediate_poll() -> bool {
    !WIFI_STOPPED.load(Ordering::Acquire) && WIFI_S3_RESUME_PROGRESSED.load(Ordering::Acquire)
}

pub fn poll_tick() {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return;
    }
    if WIFI_S3_RESUME_ACTIVE.load(Ordering::Acquire) {
        let _ = step_init(true, false);
        return;
    }
    let mut guard = WIFI_STATE.lock();
    if let Some(svc) = guard.as_mut() {
        svc.poll_once(cpu::now_nanos());
    }
}
