use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::wifi::crypto::hmac_sha1;
use cranos_runtime::wifi::mlme::{MlmeAction, MlmeState, WifiMlme};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};

use crate::net::{self, NetDevice};
use crate::sync::SpinMutex;
use crate::wifi::ax200::{Ax200Hw, RxEvent};
use crate::wifi::store;
use crate::{cpu, kprintln};

const MAX_RX_ETH_QUEUE: usize = 128;

#[derive(Clone, Debug)]
pub struct WifiScanEntry {
    pub ssid: String,
    pub bssid: [u8; 6],
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: &'static str,
    pub joinable: bool,
}

#[derive(Clone, Debug)]
pub struct WifiSavedProfileSummary {
    pub ssid: String,
    pub security: &'static str,
    pub auto_connect: bool,
}

#[derive(Clone, Debug)]
pub struct WifiInterfaceInfo {
    pub available: bool,
    pub airgap_blocked: bool,
    pub state: &'static str,
    pub data_port_open: bool,
    pub mac: [u8; 6],
    pub fw_version: String,
    pub ssid: Option<String>,
    pub bssid: Option<[u8; 6]>,
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: Option<&'static str>,
    pub retry_attempts: u32,
    pub last_error: Option<String>,
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub tx_errors: u64,
    pub rx_ccmp_errors: u64,
    pub rx_replays: u64,
}

impl WifiInterfaceInfo {
    fn unavailable(airgap_blocked: bool, err: Option<String>) -> Self {
        Self {
            available: false,
            airgap_blocked,
            state: if airgap_blocked {
                "airgap"
            } else {
                "unavailable"
            },
            data_port_open: false,
            mac: [0; 6],
            fw_version: String::new(),
            ssid: None,
            bssid: None,
            channel: 0,
            freq_mhz: 0,
            rssi_dbm: 0,
            security: None,
            retry_attempts: 0,
            last_error: err,
            tx_packets: 0,
            rx_packets: 0,
            tx_errors: 0,
            rx_ccmp_errors: 0,
            rx_replays: 0,
        }
    }
}

struct WifiService {
    hw: Ax200Hw,
    mlme: WifiMlme,
    store: WifiProfileStore,
    rx_eth_queue: VecDeque<Vec<u8>>,
    pending_autoconnect: bool,
    last_hw_error: Option<String>,
}

static WIFI_STATE: SpinMutex<Option<WifiService>> = SpinMutex::new(None);
static WIFI_INIT_ERROR: SpinMutex<Option<String>> = SpinMutex::new(None);
static WIFI_AIRGAP_BLOCKED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn cpu_has_rdrand() -> bool {
    let ecx: u32;
    unsafe {
        asm!(
            "push rbx",
            "mov eax, 1",
            "cpuid",
            "pop rbx",
            out("ecx") ecx,
            out("eax") _,
            out("edx") _,
            options(nomem)
        );
    }
    (ecx & (1 << 30)) != 0
}

fn read_rdrand64() -> Option<u64> {
    if !cpu_has_rdrand() {
        return None;
    }
    for _ in 0..16 {
        let mut val: u64;
        let ok: u8;
        unsafe {
            asm!(
                "rdrand {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack)
            );
        }
        if ok != 0 {
            return Some(val);
        }
    }
    None
}

// Mixes hardware RDRAND (when available), RDTSC monotonic time, STA MAC, and an atomic
// counter through HMAC-SHA1 to produce a fresh 32-byte WPA2 SNonce.
fn generate_snonce(sta_mac: [u8; 6]) -> [u8; 32] {
    let mut seed = [0u8; 64];
    for chunk in seed[..32].chunks_exact_mut(8) {
        let v =
            read_rdrand64().unwrap_or_else(|| cpu::now_nanos().wrapping_mul(0x9E37_79B9_7F4A_7C15));
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    seed[32..40].copy_from_slice(&cpu::now_nanos().to_le_bytes());
    seed[40..48].copy_from_slice(&NONCE_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    seed[48..54].copy_from_slice(&sta_mac);
    let d1 = hmac_sha1(&seed[..32], &seed[32..]);
    let d2 = hmac_sha1(&seed[32..], &d1);
    let mut out = [0u8; 32];
    out[..20].copy_from_slice(&d1);
    out[20..32].copy_from_slice(&d2[..12]);
    out
}

impl WifiService {
    fn execute_actions(&mut self, actions: Vec<MlmeAction>) {
        for action in actions {
            match action {
                MlmeAction::StartScan { channels } => {
                    if let Err(err) = self.hw.start_scan(&channels) {
                        kprintln!("[wifi] start_scan failed: {err}");
                        self.last_hw_error = Some(err);
                    }
                }
                MlmeAction::TuneChannel { channel, freq_mhz } => {
                    if let Some(bss) = self.mlme.active_bss().cloned() {
                        if let Err(err) = self.hw.tune_and_prepare_bss(
                            bss.bssid,
                            channel,
                            freq_mhz,
                            bss.beacon_interval,
                        ) {
                            kprintln!("[wifi] tune_and_prepare_bss failed: {err}");
                            self.last_hw_error = Some(err);
                        }
                    }
                }
                MlmeAction::ConfigureBss { bssid, aid } => {
                    let bi = self.mlme.active_bss().map_or(100, |b| b.beacon_interval);
                    if let Err(err) = self.hw.configure_associated(bssid, aid, bi) {
                        kprintln!("[wifi] configure_associated failed: {err}");
                        self.last_hw_error = Some(err);
                    }
                }
                MlmeAction::SendMgmt(frame) => {
                    let _ = self.hw.send_mgmt(&frame);
                }
                MlmeAction::SendEapol { dst_mac, payload } => {
                    let protected = self.hw.is_ptk_installed();
                    let _ = self.hw.send_eapol(dst_mac, &payload, protected);
                }
                MlmeAction::InstallPairwiseKey { tk, .. } => {
                    if let Err(err) = self.hw.install_pairwise_key(tk) {
                        kprintln!("[wifi] install_pairwise_key failed: {err}");
                        self.last_hw_error = Some(err);
                    }
                }
                MlmeAction::InstallGroupKey { key_id, gtk, .. } => {
                    if let Err(err) = self.hw.install_group_key(key_id, gtk) {
                        kprintln!("[wifi] install_group_key failed: {err}");
                        self.last_hw_error = Some(err);
                    }
                }
                MlmeAction::ClearKeys => {
                    self.hw.clear_keys();
                }
                MlmeAction::SetDataPortOpen(open) => {
                    if open {
                        self.last_hw_error = None;
                        if let Some(bss) = self.mlme.active_bss() {
                            kprintln!(
                                "[wifi] Data port OPEN: ssid='{}' ch={} ({} MHz) rssi={} dBm sec={}",
                                bss.ssid,
                                bss.channel,
                                bss.freq_mhz,
                                bss.rssi_dbm,
                                bss.security.as_str()
                            );
                        }
                    } else {
                        kprintln!("[wifi] Data port CLOSED");
                    }
                }
            }
        }

        // Tear down firmware PHY/MAC/STA contexts only after any polite Deauth has been sent.
        if self.mlme.active_bss().is_none() && self.hw.has_active_bss() {
            self.hw.teardown_bss();
        }
    }

    fn poll_once(&mut self, now_ns: u64) {
        let mut events = Vec::new();
        self.hw.poll_events(&mut events);
        for ev in events {
            match ev {
                RxEvent::BeaconOrProbe {
                    frame,
                    freq_mhz,
                    rssi_dbm,
                } => {
                    self.mlme
                        .on_beacon_or_probe(&frame, freq_mhz, rssi_dbm, now_ns);
                }
                RxEvent::Mgmt { frame } => {
                    let actions = self.mlme.on_mgmt_frame(&frame, now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions);
                    }
                }
                RxEvent::Eapol { src_mac, payload } => {
                    let actions = self.mlme.on_eapol_frame(src_mac, &payload, now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions);
                    }
                }
                RxEvent::EthData(eth) => {
                    if self.mlme.is_data_port_open() && self.rx_eth_queue.len() < MAX_RX_ETH_QUEUE {
                        self.rx_eth_queue.push_back(eth);
                    }
                }
                RxEvent::ScanComplete => {
                    let actions = self.mlme.on_scan_complete(now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions);
                    }
                    if self.pending_autoconnect && self.mlme.state() == MlmeState::Idle {
                        self.pending_autoconnect = false;
                        self.try_autoconnect_from_scan(now_ns);
                    }
                }
                RxEvent::BeaconLoss => {
                    let actions = self.mlme.on_beacon_loss(now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions);
                    }
                }
                RxEvent::HwError => {
                    self.last_hw_error = Some(String::from("AX200 firmware error interrupt"));
                    let actions = self.mlme.on_beacon_loss(now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions);
                    }
                }
            }
        }

        let next_nonce = if self.mlme.state() == MlmeState::Backoff {
            Some(generate_snonce(self.hw.mac()))
        } else {
            None
        };
        let tick_actions = self.mlme.tick(now_ns, next_nonce);
        if !tick_actions.is_empty() {
            self.execute_actions(tick_actions);
        }
    }

    fn try_autoconnect_from_scan(&mut self, now_ns: u64) {
        let ssids: Vec<&str> = self
            .mlme
            .scan_results()
            .iter()
            .map(|b| b.ssid.as_str())
            .collect();
        let Some(profile) = self.store.best_match_for_ssids(ssids).cloned() else {
            return;
        };
        kprintln!(
            "[wifi] Auto-connecting saved profile: {}",
            profile.redacted_summary()
        );
        let snonce = generate_snonce(self.hw.mac());
        let actions = self.mlme.connect(profile, snonce, now_ns);
        self.execute_actions(actions);
    }

    fn is_encrypted_link(&self) -> bool {
        self.hw.is_ptk_installed()
    }
}

struct Ax200NetDevice {
    pci_loc: (u8, u8, u8),
    pci_ids: (u16, u16),
    mmio_base: u64,
    mac: [u8; 6],
}

impl NetDevice for Ax200NetDevice {
    fn driver_name(&self) -> &'static str {
        "Intel AX200"
    }

    fn link_kind(&self) -> LinkKind {
        LinkKind::Wifi
    }

    fn pci_loc(&self) -> (u8, u8, u8) {
        self.pci_loc
    }

    fn pci_ids(&self) -> (u16, u16) {
        self.pci_ids
    }

    fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link_status(&self) -> (bool, u32, bool) {
        let guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_ref() else {
            return (false, 0, false);
        };
        let open = svc.mlme.is_data_port_open();
        (open, if open { 54 } else { 0 }, true)
    }

    fn set_promisc(&self, _enable: bool) {}

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        let mut guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_mut() else {
            return false;
        };
        if !svc.mlme.is_data_port_open() {
            return false;
        }
        let encrypted = svc.is_encrypted_link();
        svc.hw.send_eth_frame(frame, encrypted)
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        let mut guard = WIFI_STATE.lock();
        let svc = guard.as_mut()?;
        if svc.rx_eth_queue.is_empty() {
            svc.poll_once(cpu::now_nanos());
        }
        let frame = svc.rx_eth_queue.pop_front()?;
        let n = frame.len().min(out.len());
        out[..n].copy_from_slice(&frame[..n]);
        Some(n)
    }

    fn counters(&self) -> (u64, u64) {
        let guard = WIFI_STATE.lock();
        guard.as_ref().map_or((0, 0), |svc| svc.hw.counters())
    }

    fn shutdown_dma(&self) {
        let mut guard = WIFI_STATE.lock();
        if let Some(svc) = guard.as_mut() {
            svc.hw.shutdown_dma();
        }
    }
}

pub fn init(pml4_phys: u64, airgap_mode: bool) -> bool {
    if airgap_mode {
        WIFI_AIRGAP_BLOCKED.store(true, Ordering::Release);
        kprintln!("[wifi] Airgap mode active — wireless hardware probe disabled");
        return false;
    }

    let hw = match Ax200Hw::probe_and_init(pml4_phys) {
        Ok(Some(hw)) => hw,
        Ok(None) => return false,
        Err(err) => {
            kprintln!("[wifi] AX200 initialization failed: {err}");
            *WIFI_INIT_ERROR.lock() = Some(err);
            return false;
        }
    };

    let dev = Ax200NetDevice {
        pci_loc: hw.pci_loc(),
        pci_ids: hw.pci_ids(),
        mmio_base: hw.mmio_base(),
        mac: hw.mac(),
    };
    let mac = hw.mac();
    let profile_store = store::restore_profiles();
    let has_autoconnect = profile_store.profiles().iter().any(|p| p.auto_connect);
    let mut svc = WifiService {
        hw,
        mlme: WifiMlme::new(mac),
        store: profile_store,
        rx_eth_queue: VecDeque::new(),
        pending_autoconnect: has_autoconnect,
        last_hw_error: None,
    };

    if has_autoconnect {
        let actions = svc.mlme.start_scan(cpu::now_nanos());
        svc.execute_actions(actions);
    }

    // Store WifiService and drop WIFI_STATE lock BEFORE registering into net::NET_STATE
    // to uphold the strict NET_STATE -> WIFI_STATE lock hierarchy.
    *WIFI_STATE.lock() = Some(svc);

    if let Some(iface_id) = net::register_device(Box::new(dev)) {
        kprintln!(
            "[wifi] Registered Intel AX200 as network interface {:?}",
            iface_id
        );
        true
    } else {
        kprintln!("[wifi] Failed to register AX200 with network stack");
        false
    }
}

pub fn poll_tick() {
    let mut guard = WIFI_STATE.lock();
    if let Some(svc) = guard.as_mut() {
        svc.poll_once(cpu::now_nanos());
    }
}

pub fn request_scan() -> Result<(), String> {
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let actions = svc.mlme.start_scan(cpu::now_nanos());
    svc.execute_actions(actions);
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
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let profile = svc
        .store
        .find(ssid)
        .cloned()
        .ok_or_else(|| String::from("saved Wi-Fi profile not found"))?;
    svc.pending_autoconnect = false;
    let snonce = generate_snonce(svc.hw.mac());
    kprintln!(
        "[wifi] Connecting saved profile: {}",
        profile.redacted_summary()
    );
    let actions = svc.mlme.connect(profile, snonce, cpu::now_nanos());
    svc.execute_actions(actions);
    Ok(())
}

fn connect_profile(profile: WifiProfile, save: bool) -> Result<(), String> {
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    if save {
        svc.store.upsert(profile.clone()).map_err(String::from)?;
        store::persist_profiles(&svc.store)?;
    }
    svc.pending_autoconnect = false;
    let snonce = generate_snonce(svc.hw.mac());
    kprintln!("[wifi] Connecting: {}", profile.redacted_summary());
    let actions = svc.mlme.connect(profile, snonce, cpu::now_nanos());
    svc.execute_actions(actions);
    Ok(())
}

pub fn disconnect() -> Result<(), String> {
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    svc.pending_autoconnect = false;
    svc.rx_eth_queue.clear();
    let actions = svc.mlme.disconnect();
    svc.execute_actions(actions);
    Ok(())
}

pub fn forget_profile(ssid: &str) -> Result<bool, String> {
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    let removed = svc.store.remove(ssid);
    if removed {
        store::persist_profiles(&svc.store)?;
    }
    Ok(removed)
}

pub fn status_info() -> WifiInterfaceInfo {
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
        let init_err = WIFI_INIT_ERROR.lock().clone();
        return WifiInterfaceInfo::unavailable(airgap, init_err);
    };
    let snap = svc.mlme.status();
    let (tx_packets, rx_packets) = svc.hw.counters();
    let (tx_errors, rx_ccmp_errors, rx_replays) = svc.hw.error_counters();
    WifiInterfaceInfo {
        available: true,
        airgap_blocked: false,
        state: snap.state.as_str(),
        data_port_open: snap.data_port_open,
        mac: svc.hw.mac(),
        fw_version: String::from(svc.hw.firmware_version()),
        ssid: snap.ssid,
        bssid: snap.bssid,
        channel: snap.channel,
        freq_mhz: snap.freq_mhz,
        rssi_dbm: snap.rssi_dbm,
        security: snap.security.map(|s| s.as_str()),
        retry_attempts: snap.retry_attempts,
        last_error: snap.last_error.or_else(|| svc.last_hw_error.clone()),
        tx_packets,
        rx_packets,
        tx_errors,
        rx_ccmp_errors,
        rx_replays,
    }
}

pub fn scan_results() -> Vec<WifiScanEntry> {
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        return Vec::new();
    };
    svc.mlme
        .scan_results()
        .iter()
        .map(|b| WifiScanEntry {
            ssid: b.ssid.clone(),
            bssid: b.bssid,
            channel: b.channel,
            freq_mhz: b.freq_mhz,
            rssi_dbm: b.rssi_dbm,
            security: b.security.as_str(),
            joinable: b.security.supports_wpa2_psk()
                || b.security == cranos_runtime::wifi::frame::SecurityKind::Open,
        })
        .collect()
}

pub fn saved_profiles() -> Vec<WifiSavedProfileSummary> {
    let guard = WIFI_STATE.lock();
    let Some(svc) = guard.as_ref() else {
        return Vec::new();
    };
    store::redacted_summaries(&svc.store)
        .into_iter()
        .map(|(ssid, security, auto_connect)| WifiSavedProfileSummary {
            ssid,
            security,
            auto_connect,
        })
        .collect()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn fmt_mac(mac: [u8; 6]) -> String {
    format!(
        "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]
    )
}

pub fn status_json() -> String {
    let info = status_info();
    let scans = scan_results();
    let profiles = saved_profiles();

    let ssid_json = info.ssid.as_deref().map_or_else(
        || String::from("null"),
        |s| format!("\"{}\"", json_escape(s)),
    );
    let bssid_json = info
        .bssid
        .map_or_else(|| String::from("null"), |b| format!("\"{}\"", fmt_mac(b)));
    let sec_json = info
        .security
        .map_or_else(|| String::from("null"), |s| format!("\"{s}\""));
    let err_json = info.last_error.as_deref().map_or_else(
        || String::from("null"),
        |e| format!("\"{}\"", json_escape(e)),
    );

    let mut scan_arr = String::from("[");
    for (i, e) in scans.iter().enumerate() {
        if i > 0 {
            scan_arr.push(',');
        }
        scan_arr.push_str(&format!(
            "{{\"ssid\":\"{}\",\"bssid\":\"{}\",\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":\"{}\",\"joinable\":{}}}",
            json_escape(&e.ssid),
            fmt_mac(e.bssid),
            e.channel,
            e.freq_mhz,
            e.rssi_dbm,
            e.security,
            e.joinable
        ));
    }
    scan_arr.push(']');

    let mut prof_arr = String::from("[");
    for (i, p) in profiles.iter().enumerate() {
        if i > 0 {
            prof_arr.push(',');
        }
        prof_arr.push_str(&format!(
            "{{\"ssid\":\"{}\",\"security\":\"{}\",\"auto_connect\":{}}}",
            json_escape(&p.ssid),
            p.security,
            p.auto_connect
        ));
    }
    prof_arr.push(']');

    format!(
        "{{\"available\":{},\"airgap_blocked\":{},\"state\":\"{}\",\"data_port_open\":{},\"mac\":\"{}\",\"fw_version\":\"{}\",\"ssid\":{},\"bssid\":{},\"channel\":{},\"freq_mhz\":{},\"rssi_dbm\":{},\"security\":{},\"retry_attempts\":{},\"last_error\":{},\"tx_packets\":{},\"rx_packets\":{},\"tx_errors\":{},\"rx_ccmp_errors\":{},\"rx_replays\":{},\"scan_results\":{},\"saved_profiles\":{}}}",
        info.available,
        info.airgap_blocked,
        info.state,
        info.data_port_open,
        fmt_mac(info.mac),
        json_escape(&info.fw_version),
        ssid_json,
        bssid_json,
        info.channel,
        info.freq_mhz,
        info.rssi_dbm,
        sec_json,
        info.retry_attempts,
        err_json,
        info.tx_packets,
        info.rx_packets,
        info.tx_errors,
        info.rx_ccmp_errors,
        info.rx_replays,
        scan_arr,
        prof_arr,
    )
}

pub fn shutdown_for_reboot() {
    if let Some(mut guard) = WIFI_STATE.try_lock()
        && let Some(svc) = guard.as_mut()
    {
        svc.hw.teardown_bss();
        svc.hw.shutdown_dma();
    }
}
