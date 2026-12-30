use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::RedactedWifiProfileDisplay;
use cranos_runtime::net_irq::IrqMode;
use cranos_runtime::wifi::controller::WifiController;
use cranos_runtime::wifi::mlme::WifiStatusSnapshot;
use cranos_runtime::wifi::s3::WifiS3ReconnectPlan;

use crate::net;
use crate::wifi::ax200::Ax200Hw;
use crate::wifi::store;
use crate::{cpu, kprintln};

use super::super::net_dev::Ax200NetDevice;
use super::super::rng::snonce_for_profile;
use super::super::types::{
    WIFI_DATA_PORT_OPEN, WIFI_DMA_SHUTDOWN, WIFI_INIT_ERROR, WIFI_LINK_EPOCH, WIFI_NET_REGISTERED,
    WIFI_S3_STATE, WIFI_S3_STORE, WIFI_STATE, WIFI_STOPPED, WifiService, WifiUiSig,
};

pub(super) fn publish_ready_hw(mut hw: Ax200Hw) -> bool {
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
