use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::RedactedWifiProfileDisplay;
use cranos_runtime::net_irq::IrqMode;
use cranos_runtime::wifi::controller::WifiController;
use cranos_runtime::wifi::init::{FirmwareStep, WifiInitOps, WifiInitOutcome, WifiInitScheduler};
use cranos_runtime::wifi::mlme::WifiStatusSnapshot;
use cranos_runtime::wifi::s3::WifiS3ReconnectPlan;

use crate::net;
use crate::wifi::ax200::{Ax200Hw, Ax200PciProbe};
use crate::wifi::firmware::{FirmwareLoadProgress, IncrementalFirmwareLoader, ParsedFirmware};
use crate::wifi::store;
use crate::{cpu, kprintln};

use super::net_dev::Ax200NetDevice;
use super::rng::snonce_for_profile;
use super::types::{
    WIFI_AIRGAP_BLOCKED, WIFI_DATA_PORT_OPEN, WIFI_DMA_SHUTDOWN, WIFI_INIT, WIFI_INIT_ERROR,
    WIFI_LINK_EPOCH, WIFI_NET_REGISTERED, WIFI_S3_RESUME_ACTIVE, WIFI_S3_RESUME_PROGRESSED,
    WIFI_S3_STATE, WIFI_S3_STORE, WIFI_STATE, WIFI_STOPPED, WIFI_UI_REV, WifiService, WifiUiSig,
};

const FW_DECODE_BUDGET_NS: u64 = 2_000_000;

pub(super) struct KernelWifiInitOps {
    probe: Option<Ax200PciProbe>,
    loader: IncrementalFirmwareLoader,
    fw: Option<ParsedFirmware>,
    pub(super) hw: Option<Ax200Hw>,
}

impl KernelWifiInitOps {
    fn new(probe: Ax200PciProbe) -> Self {
        Self {
            probe: Some(probe),
            loader: IncrementalFirmwareLoader::new(),
            fw: None,
            hw: None,
        }
    }
}

impl WifiInitOps for KernelWifiInitOps {
    fn step_firmware(&mut self, volumes_ready: bool) -> FirmwareStep {
        match self
            .loader
            .step(cpu::now_nanos, FW_DECODE_BUDGET_NS, volumes_ready)
        {
            Ok(FirmwareLoadProgress::Deferred) => FirmwareStep::Deferred,
            Ok(FirmwareLoadProgress::More) => FirmwareStep::More,
            Ok(FirmwareLoadProgress::Ready(fw)) => {
                let Some(probe) = self.probe.take() else {
                    return FirmwareStep::Failed(String::from("AX200 PCI probe missing"));
                };
                match Ax200Hw::from_probe_and_firmware(probe, &fw) {
                    Ok(hw) => {
                        self.hw = Some(hw);
                        self.fw = Some(fw);
                        FirmwareStep::Ready
                    }
                    Err(err) => FirmwareStep::Failed(err),
                }
            }
            Err(err) => FirmwareStep::Failed(err),
        }
    }

    fn request_hw_ready(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.request_hw_ready();
        }
    }

    fn poll_hw_ready(&mut self) -> bool {
        self.hw.as_ref().is_some_and(Ax200Hw::poll_hw_ready)
    }

    fn disable_link_pwr_mgmt(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.disable_link_pwr_mgmt();
        }
    }

    fn request_prepare(&mut self) {
        if let Some(hw) = self.hw.as_ref() {
            hw.request_prepare();
        }
    }

    fn start_sw_reset(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_ref() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.start_sw_reset()
    }

    fn start_firmware_load(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        let Some(fw) = self.fw.take() else {
            return Err(String::from("AX200 parsed firmware missing"));
        };
        hw.start_firmware_load(&fw)
    }

    fn poll_alive(&mut self) -> Result<bool, String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        Ok(hw.poll_alive_once())
    }

    fn alive_timeout_error(&mut self) -> String {
        self.hw.as_ref().map_or_else(
            || String::from("AX200 firmware ALIVE timeout"),
            Ax200Hw::alive_timeout_error,
        )
    }

    fn send_init_cmds(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.send_init_cmds()
    }

    fn poll_init_complete(&mut self) -> Result<bool, String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        Ok(hw.poll_init_complete_once())
    }

    fn finish_mvm(&mut self) -> Result<(), String> {
        let Some(hw) = self.hw.as_mut() else {
            return Err(String::from("AX200 hardware handle missing"));
        };
        hw.finish_mvm_init()
    }

    fn on_failed(&mut self, err: String) {
        if let Some(mut hw) = self.hw.take() {
            hw.shutdown_dma();
        }
        self.fw = None;
        kprintln!("[wifi] AX200 initialization failed: {err}");
        *WIFI_INIT_ERROR.lock() = Some(err);
    }
}

pub(super) struct WifiInitState {
    scheduler: WifiInitScheduler,
    pub(super) ops: KernelWifiInitOps,
}

fn publish_ready_hw(mut hw: Ax200Hw) -> bool {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        hw.shutdown_dma();
        WIFI_DMA_SHUTDOWN.store(true, Ordering::Release);
        return false;
    }

    let hw_mac = hw.mac();
    let msi_enabled = hw.irq_stats().mode == IrqMode::Msi;
    let dev = Ax200NetDevice {
        pci_loc: hw.pci_loc(),
        pci_ids: hw.pci_ids(),
        mmio_base: hw.mmio_base(),
        mac: hw_mac,
    };
    let profile_store = WIFI_S3_STORE
        .lock()
        .take()
        .unwrap_or_else(store::restore_profiles);
    let has_autoconnect = profile_store.profiles().iter().any(|p| p.auto_connect);
    let reconnect_plan = WIFI_S3_STATE.lock().on_init_ready(has_autoconnect);
    let mut svc = WifiService {
        ctrl: WifiController::new(hw),
        store: profile_store,
        pending_autoconnect: false,
        last_ui_sig: WifiUiSig::default(),
        status_scratch: WifiStatusSnapshot::default(),
    };

    let now_ns = cpu::now_nanos();
    match reconnect_plan {
        WifiS3ReconnectPlan::DirectProfile(profile) => match snonce_for_profile(&profile, hw_mac) {
            Ok(snonce) => {
                kprintln!(
                    "[wifi] Reconnecting pre-S3 profile: {}",
                    RedactedWifiProfileDisplay {
                        ssid: &profile.ssid,
                        security: profile.credentials.kind_str(),
                        auto_connect: profile.auto_connect,
                        priority: profile.priority,
                    }
                );
                WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
                svc.ctrl.connect(profile, snonce, now_ns);
            }
            Err(err) => {
                kprintln!("[wifi] Pre-S3 reconnect aborted: {err}");
                if has_autoconnect {
                    svc.pending_autoconnect = true;
                    svc.ctrl.start_scan(now_ns);
                }
            }
        },
        WifiS3ReconnectPlan::SavedAutoConnect => {
            svc.pending_autoconnect = true;
            svc.ctrl.start_scan(now_ns);
        }
        WifiS3ReconnectPlan::None => {}
    }
    svc.note_ui_change();

    // Store WifiService and drop WIFI_STATE lock BEFORE registering or refreshing net::NET_STATE
    // to uphold the strict NET_STATE -> WIFI_STATE lock hierarchy.
    {
        let mut guard = WIFI_STATE.lock();
        if WIFI_STOPPED.load(Ordering::Acquire) {
            svc.ctrl.hw_mut().teardown_bss();
            svc.ctrl.hw_mut().shutdown_dma();
            WIFI_DMA_SHUTDOWN.store(true, Ordering::Release);
            return false;
        }
        *guard = Some(svc);
    }

    if WIFI_NET_REGISTERED.load(Ordering::Acquire) {
        WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
        net::refresh_irq_capable();
        kprintln!(
            "[wifi] Restored Intel AX200 on existing wlan0 interface (msi={})",
            msi_enabled
        );
        return true;
    }

    if let Some(iface_id) = net::register_device(Box::new(dev)) {
        WIFI_NET_REGISTERED.store(true, Ordering::Release);
        kprintln!(
            "[wifi] Registered Intel AX200 as network interface {:?}",
            iface_id
        );
        true
    } else {
        // Roll back live hardware cleanly so no orphan DMA device remains in WIFI_STATE.
        WIFI_STOPPED.store(true, Ordering::Release);
        WIFI_DATA_PORT_OPEN.store(false, Ordering::Release);
        if let Some(mut rolled_back) = WIFI_STATE.lock().take() {
            rolled_back.ctrl.hw_mut().teardown_bss();
            rolled_back.ctrl.hw_mut().shutdown_dma();
            WIFI_DMA_SHUTDOWN.store(true, Ordering::Release);
        }
        let err = String::from("failed to register AX200 with network stack");
        kprintln!("[wifi] {err}; rolled back DMA state");
        *WIFI_INIT_ERROR.lock() = Some(err);
        false
    }
}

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
