use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_io_drivers_hotpath::{
    WifiProfileView, WifiScanView, WifiStatusView, write_wifi_status_json_into,
};
use cranos_runtime::net_irq::NicIrqStats;

use crate::wifi::store;

use super::types::{
    WIFI_AIRGAP_BLOCKED, WIFI_INIT_ERROR, WIFI_STATE, WIFI_STOPPED, WifiInterfaceInfo,
    WifiSavedProfileSummary, WifiScanEntry,
};

pub fn status_info() -> WifiInterfaceInfo {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return WifiInterfaceInfo::unavailable(false, Some(String::from("Wi-Fi device stopped")));
    }
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
        let init_err = WIFI_INIT_ERROR.lock().clone();
        return WifiInterfaceInfo::unavailable(airgap, init_err);
    };
    let snap = svc.ctrl.status();
    let (tx_packets, rx_packets) = svc.ctrl.hw().counters();
    let (tx_errors, rx_ccmp_errors, rx_replays) = svc.ctrl.hw().error_counters();
    let (rx_duplicates, rx_replays_ooo) = svc.ctrl.hw().replay_diagnostics();
    let link_mode = svc.ctrl.hw().link_mode().as_str();
    let channel_width_mhz = svc.ctrl.hw().channel_width_mhz();
    let link_speed_mbps = svc.ctrl.hw().link_speed_mbps();
    WifiInterfaceInfo {
        available: true,
        airgap_blocked: false,
        state: snap.state.as_str(),
        data_port_open: snap.data_port_open,
        mac: svc.ctrl.hw().mac(),
        fw_version: String::from(svc.ctrl.hw().firmware_version()),
        ssid: snap.ssid,
        bssid: snap.bssid,
        channel: snap.channel,
        freq_mhz: snap.freq_mhz,
        rssi_dbm: snap.rssi_dbm,
        security: snap.security.map(|s| s.as_str()),
        retry_attempts: snap.retry_attempts,
        last_error: snap.last_error,
        tx_packets,
        rx_packets,
        tx_errors,
        rx_ccmp_errors,
        rx_replays,
        rx_duplicates,
        rx_replays_ooo,
        link_mode,
        channel_width_mhz,
        link_speed_mbps,
    }
}

pub fn scan_results() -> Vec<WifiScanEntry> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Vec::new();
    }
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        return Vec::new();
    };
    let entries = svc.ctrl.mlme().scan_results();
    let mut out = Vec::with_capacity(entries.len());
    for b in entries {
        out.push(WifiScanEntry {
            ssid: b.ssid.clone(),
            bssid: b.bssid,
            channel: b.channel,
            freq_mhz: b.freq_mhz,
            rssi_dbm: b.rssi_dbm,
            security: b.security.as_str(),
            joinable: b.security.supports_wpa2_psk()
                || b.security == cranos_runtime::wifi::frame::SecurityKind::Open,
        });
    }
    out
}

pub fn saved_profiles() -> Vec<WifiSavedProfileSummary> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Vec::new();
    }
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        return Vec::new();
    };
    let summaries = store::redacted_summaries(&svc.store);
    let mut out = Vec::with_capacity(summaries.len());
    for (ssid, security, auto_connect) in summaries {
        out.push(WifiSavedProfileSummary {
            ssid,
            security,
            auto_connect,
        });
    }
    out
}

fn unavailable_status_view(airgap_blocked: bool, last_error: Option<&str>) -> WifiStatusView<'_> {
    WifiStatusView {
        available: false,
        airgap_blocked,
        state: "unavailable",
        data_port_open: false,
        mac: [0; 6],
        fw_version: "",
        ssid: None,
        bssid: None,
        channel: 0,
        freq_mhz: 0,
        rssi_dbm: 0,
        security: None,
        link_mode: "legacy",
        channel_width_mhz: 20,
        link_speed_mbps: 0,
        retry_attempts: 0,
        last_error,
        tx_packets: 0,
        rx_packets: 0,
        tx_errors: 0,
        rx_ccmp_errors: 0,
        rx_replays: 0,
        rx_duplicates: 0,
        rx_replays_ooo: 0,
        irq: NicIrqStats::default(),
    }
}

pub fn status_json() -> String {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        let view = unavailable_status_view(false, Some("Wi-Fi device stopped"));
        let mut out = String::with_capacity(512);
        let _ =
            write_wifi_status_json_into(&mut out, &view, core::iter::empty(), core::iter::empty());
        return out;
    }

    let mut guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_mut() else {
        let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
        let init_err_guard = WIFI_INIT_ERROR.lock();
        let view = unavailable_status_view(airgap, init_err_guard.as_deref());
        let mut out = String::with_capacity(512);
        let _ =
            write_wifi_status_json_into(&mut out, &view, core::iter::empty(), core::iter::empty());
        return out;
    };

    svc.ctrl.mlme().status_into(&mut svc.status_scratch);
    let data_port_open = svc.ctrl.is_data_port_open();
    let hw = svc.ctrl.hw();
    let (tx_packets, rx_packets) = hw.counters();
    let (tx_errors, rx_ccmp_errors, rx_replays) = hw.error_counters();
    let (rx_duplicates, rx_replays_ooo) = hw.replay_diagnostics();
    let view = WifiStatusView {
        available: true,
        airgap_blocked: false,
        state: svc.status_scratch.state.as_str(),
        data_port_open,
        mac: hw.mac(),
        fw_version: hw.firmware_version(),
        ssid: svc.ctrl.mlme().current_ssid(),
        bssid: svc.status_scratch.bssid,
        channel: svc.status_scratch.channel,
        freq_mhz: svc.status_scratch.freq_mhz,
        rssi_dbm: svc.status_scratch.rssi_dbm,
        security: svc.status_scratch.security.map(|s| s.as_str()),
        link_mode: hw.link_mode().as_str(),
        channel_width_mhz: hw.channel_width_mhz(),
        link_speed_mbps: hw.link_speed_mbps(),
        retry_attempts: svc.status_scratch.retry_attempts,
        last_error: svc.ctrl.last_error_str(),
        tx_packets,
        rx_packets,
        tx_errors,
        rx_ccmp_errors,
        rx_replays,
        rx_duplicates,
        rx_replays_ooo,
        irq: hw.irq_stats(),
    };
    let raw_scans = svc.ctrl.mlme().scan_results();
    let raw_profiles = svc.store.profiles();
    let mut out = String::with_capacity(512 + raw_scans.len() * 144 + raw_profiles.len() * 64);
    let _ = write_wifi_status_json_into(
        &mut out,
        &view,
        raw_scans.iter().map(|b| WifiScanView {
            ssid: &b.ssid,
            bssid: b.bssid,
            channel: b.channel,
            freq_mhz: b.freq_mhz,
            rssi_dbm: b.rssi_dbm,
            security: b.security.as_str(),
            joinable: b.security.supports_wpa2_psk()
                || b.security == cranos_runtime::wifi::frame::SecurityKind::Open,
        }),
        raw_profiles.iter().map(|p| WifiProfileView {
            ssid: &p.ssid,
            security: p.credentials.kind_str(),
            auto_connect: p.auto_connect,
        }),
    );
    out
}
