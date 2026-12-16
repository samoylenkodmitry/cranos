use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::wifi::controller::WifiController;
use cranos_runtime::wifi::crypto::hmac_sha1;
use cranos_runtime::wifi::profile::{WifiCredentials, WifiProfile, WifiProfileStore};

use crate::net::{self, NetDevice};
use crate::sync::SpinMutex;
use crate::wifi::ax200::Ax200Hw;
use crate::wifi::store;
use crate::{cpu, kprintln};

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
            state: "unavailable",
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
    ctrl: WifiController<Ax200Hw>,
    store: WifiProfileStore,
    pending_autoconnect: bool,
}

static WIFI_STATE: SpinMutex<Option<WifiService>> = SpinMutex::new(None);
static WIFI_INIT_ERROR: SpinMutex<Option<String>> = SpinMutex::new(None);
static WIFI_AIRGAP_BLOCKED: AtomicBool = AtomicBool::new(false);
static WIFI_STOPPED: AtomicBool = AtomicBool::new(false);
static WIFI_DMA_SHUTDOWN: AtomicBool = AtomicBool::new(false);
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

fn cpu_has_rdseed() -> bool {
    let max_leaf: u32;
    unsafe {
        asm!(
            "push rbx",
            "xor eax, eax",
            "cpuid",
            "pop rbx",
            out("eax") max_leaf,
            out("ecx") _,
            out("edx") _,
            options(nomem)
        );
    }
    if max_leaf < 7 {
        return false;
    }
    let ebx: u32;
    unsafe {
        asm!(
            "push rbx",
            "mov eax, 7",
            "xor ecx, ecx",
            "cpuid",
            "mov {ebx_out:e}, ebx",
            "pop rbx",
            ebx_out = out(reg) ebx,
            out("eax") _,
            out("ecx") _,
            out("edx") _,
            options(nomem)
        );
    }
    (ebx & (1 << 18)) != 0
}

fn read_rdseed64() -> Option<u64> {
    if !cpu_has_rdseed() {
        return None;
    }
    for _ in 0..32 {
        let mut val: u64;
        let ok: u8;
        unsafe {
            asm!(
                "rdseed {val}",
                "setc {ok}",
                val = out(reg) val,
                ok = out(reg_byte) ok,
                options(nomem, nostack)
            );
        }
        if ok != 0 {
            return Some(val);
        }
        core::hint::spin_loop();
    }
    None
}

fn read_rdrand64() -> Option<u64> {
    if !cpu_has_rdrand() {
        return None;
    }
    for _ in 0..32 {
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
        core::hint::spin_loop();
    }
    None
}

fn read_hw_rng64() -> Option<u64> {
    read_rdseed64().or_else(read_rdrand64)
}

/// Generates a 32-byte WPA2 SNonce strictly from hardware entropy (`RDSEED` / `RDRAND`) mixed
/// through HMAC-SHA1 with STA MAC, monotonic counter, and timestamp. Fails closed if hardware
/// randomness is unavailable (never falls back to predictable time-only nonces).
fn generate_snonce(sta_mac: [u8; 6]) -> Result<[u8; 32], String> {
    let mut seed = [0u8; 64];
    for chunk in seed[..32].chunks_exact_mut(8) {
        let v = read_hw_rng64().ok_or_else(|| {
            String::from("hardware RNG (RDSEED/RDRAND) unavailable for WPA2 SNonce")
        })?;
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
    Ok(out)
}

fn snonce_for_profile(profile: &WifiProfile, sta_mac: [u8; 6]) -> Result<[u8; 32], String> {
    match profile.credentials {
        WifiCredentials::Open => Ok([0u8; 32]),
        WifiCredentials::Wpa2Psk(_) => generate_snonce(sta_mac),
    }
}

impl WifiService {
    fn poll_once(&mut self, now_ns: u64) {
        let mac = self.ctrl.hw().mac();
        let scan_done_idle = self.ctrl.poll_once(now_ns, || generate_snonce(mac));
        if scan_done_idle && self.pending_autoconnect {
            self.pending_autoconnect = false;
            self.try_autoconnect_from_scan(now_ns);
        }
    }

    fn try_autoconnect_from_scan(&mut self, now_ns: u64) {
        let ssids: Vec<&str> = self
            .ctrl
            .mlme()
            .scan_results()
            .iter()
            .map(|b| b.ssid.as_str())
            .collect();
        let Some(profile) = self.store.best_match_for_ssids(ssids).cloned() else {
            return;
        };
        let snonce = match snonce_for_profile(&profile, self.ctrl.hw().mac()) {
            Ok(n) => n,
            Err(err) => {
                kprintln!("[wifi] Auto-connect aborted: {err}");
                return;
            }
        };
        kprintln!(
            "[wifi] Auto-connecting saved profile: {}",
            profile.redacted_summary()
        );
        self.ctrl.connect(profile, snonce, now_ns);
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
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return (false, 0, false);
        }
        let guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_ref() else {
            return (false, 0, false);
        };
        let open = svc.ctrl.is_data_port_open();
        (open, if open { 54 } else { 0 }, true)
    }

    fn set_promisc(&self, _enable: bool) {}

    fn send_frame(&mut self, frame: &[u8]) -> bool {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_mut() else {
            return false;
        };
        svc.ctrl.send_eth_frame(frame)
    }

    fn recv_frame(&mut self, out: &mut [u8]) -> Option<usize> {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = WIFI_STATE.lock();
        let svc = guard.as_mut()?;
        if svc.ctrl.rx_queue_len() == 0 {
            svc.poll_once(cpu::now_nanos());
        }
        let frame = svc.ctrl.pop_rx_eth()?;
        let n = frame.len().min(out.len());
        out[..n].copy_from_slice(&frame[..n]);
        Some(n)
    }

    fn counters(&self) -> (u64, u64) {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return (0, 0);
        }
        let guard = WIFI_STATE.lock();
        guard
            .as_ref()
            .map_or((0, 0), |svc| svc.ctrl.hw().counters())
    }

    fn shutdown_dma(&self) {
        // Delegates to the single idempotent, non-blocking shutdown path shared with cpu::reboot().
        shutdown_for_reboot();
    }
}

pub fn init(pml4_phys: u64, airgap_mode: bool) -> bool {
    WIFI_STOPPED.store(false, Ordering::Release);
    WIFI_DMA_SHUTDOWN.store(false, Ordering::Release);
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
    let profile_store = store::restore_profiles();
    let has_autoconnect = profile_store.profiles().iter().any(|p| p.auto_connect);
    let mut svc = WifiService {
        ctrl: WifiController::new(hw),
        store: profile_store,
        pending_autoconnect: has_autoconnect,
    };

    if has_autoconnect {
        svc.ctrl.start_scan(cpu::now_nanos());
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
        // Roll back live hardware cleanly so no orphan DMA device remains in WIFI_STATE.
        WIFI_STOPPED.store(true, Ordering::Release);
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

pub fn poll_tick() {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return;
    }
    let mut guard = WIFI_STATE.lock();
    if let Some(svc) = guard.as_mut() {
        svc.poll_once(cpu::now_nanos());
    }
}

pub fn request_scan() -> Result<(), String> {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Err(String::from("Wi-Fi device is stopped"));
    }
    let mut guard = WIFI_STATE.lock();
    let svc = guard
        .as_mut()
        .ok_or_else(|| String::from("Wi-Fi interface not available"))?;
    svc.ctrl.start_scan(cpu::now_nanos());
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
    let profile = svc
        .store
        .find(ssid)
        .cloned()
        .ok_or_else(|| String::from("saved Wi-Fi profile not found"))?;
    let snonce = snonce_for_profile(&profile, svc.ctrl.hw().mac())?;
    svc.pending_autoconnect = false;
    kprintln!(
        "[wifi] Connecting saved profile: {}",
        profile.redacted_summary()
    );
    svc.ctrl.connect(profile, snonce, cpu::now_nanos());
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
    kprintln!("[wifi] Connecting: {}", profile.redacted_summary());
    svc.ctrl.connect(profile, snonce, cpu::now_nanos());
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
    svc.ctrl.disconnect(cpu::now_nanos());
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
    store::stage_forget(&mut svc.store, ssid)
}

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
    svc.ctrl
        .mlme()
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
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return Vec::new();
    }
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

/// Single idempotent, bounded, non-blocking shutdown path for AX200 DMA quiesce.
/// Marks the Wi-Fi device stopped first so `poll_tick` and `Ax200NetDevice` can never touch
/// hardware afterward, and uses `try_lock` so a panic/fault reboot can never deadlock.
pub fn shutdown_for_reboot() {
    WIFI_STOPPED.store(true, Ordering::Release);
    if WIFI_DMA_SHUTDOWN.load(Ordering::Acquire) {
        return;
    }
    if let Some(mut guard) = WIFI_STATE.try_lock() {
        if WIFI_DMA_SHUTDOWN.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(mut svc) = guard.take() {
            svc.ctrl.hw_mut().teardown_bss();
            svc.ctrl.hw_mut().shutdown_dma();
        }
    }
}
