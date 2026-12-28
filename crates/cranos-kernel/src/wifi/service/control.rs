use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::RedactedWifiProfileDisplay;
use cranos_runtime::wifi::profile::WifiProfile;

use crate::wifi::store;
use crate::{cpu, kprintln};

use super::rng::snonce_for_profile;
use super::types::{WIFI_LINK_EPOCH, WIFI_STATE, WIFI_STOPPED};

pub fn request_scan() -> Result<(), String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    svc.ctrl.start_scan(cpu::now_nanos());
    svc.note_ui_change();
    Ok(())
}

pub fn connect_wpa2(
    ssid: &str,
    passphrase: &str,
    save: bool,
    auto_connect: bool,
) -> Result<(), String> {
    let profile =
        WifiProfile::from_passphrase(ssid, passphrase, auto_connect).map_err(String::from)?;
    connect_profile(profile, save)
}

pub fn connect_open(ssid: &str, save: bool, auto_connect: bool) -> Result<(), String> {
    let profile = WifiProfile::open(ssid, auto_connect).map_err(String::from)?;
    connect_profile(profile, save)
}

pub fn connect_saved(ssid: &str) -> Result<(), String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let profile_ref = svc
        .store
        .find(ssid)
        .ok_or_else(|| String::from("saved Wi-Fi profile not found"))?;
    let snonce = snonce_for_profile(profile_ref, svc.ctrl.hw().mac())?;
    let profile = profile_ref.clone();
    svc.pending_autoconnect = false;
    kprintln!(
        "[wifi] Connecting saved profile: {}",
        RedactedWifiProfileDisplay {
            ssid: &profile.ssid,
            security: profile.credentials.kind_str(),
            auto_connect: profile.auto_connect,
            priority: profile.priority,
        }
    );
    WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
    svc.ctrl.connect(profile, snonce, cpu::now_nanos());
    svc.note_ui_change();
    Ok(())
}

fn connect_profile(profile: WifiProfile, save: bool) -> Result<(), String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let snonce = snonce_for_profile(&profile, svc.ctrl.hw().mac())?;
    if save {
        store::stage_upsert(&mut svc.store, profile.clone())?;
    }
    svc.pending_autoconnect = false;
    kprintln!(
        "[wifi] Connecting: {}",
        RedactedWifiProfileDisplay {
            ssid: &profile.ssid,
            security: profile.credentials.kind_str(),
            auto_connect: profile.auto_connect,
            priority: profile.priority,
        }
    );
    WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
    svc.ctrl.connect(profile, snonce, cpu::now_nanos());
    svc.note_ui_change();
    Ok(())
}

pub fn disconnect() -> Result<(), String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    svc.pending_autoconnect = false;
    WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
    svc.ctrl.disconnect(cpu::now_nanos());
    svc.note_ui_change();
    Ok(())
}

pub fn forget_profile(ssid: &str) -> Result<bool, String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let removed = store::stage_forget(&mut svc.store, ssid)?;
    svc.note_ui_change();
    Ok(removed)
}
