use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_io_drivers_hotpath::{
    WifiProfileView, WifiScanView, WifiStatusView, write_wifi_status_json_into,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    RedactedWifiProfileDisplay, fnv1a64_opt_nz,
};
use cranos_runtime::net_iface::LinkKind;
use cranos_runtime::net_irq::{ArmOutcome, IrqMode, NicIrqStats};
use cranos_runtime::wifi::controller::WifiController;
use cranos_runtime::wifi::crypto::hmac_sha1;
use cranos_runtime::wifi::init::{FirmwareStep, WifiInitOps, WifiInitOutcome, WifiInitScheduler};
use cranos_runtime::wifi::mlme::WifiStatusSnapshot;
use cranos_runtime::wifi::notice::WifiLiveStatus;
use cranos_runtime::wifi::profile::{WifiCredentials, WifiProfile, WifiProfileStore};
use cranos_runtime::wifi::s3::{WifiS3ReconnectPlan, WifiS3ResumeDecision, WifiS3State};

use crate::net::{self, NetDevice};
use crate::sync::SpinMutex;
use crate::wifi::ax200::{Ax200Hw, Ax200PciProbe};
use crate::wifi::firmware::{FirmwareLoadProgress, IncrementalFirmwareLoader, ParsedFirmware};
use crate::wifi::store;
use crate::{cpu, kprintln};

#[derive(Clone, Debug)]
pub struct WifiScanEntry {
    pub ssid: String,
    #[expect(dead_code)]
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
    #[expect(dead_code)]
    pub bssid: Option<[u8; 6]>,
    pub channel: u8,
    pub freq_mhz: u16,
    pub rssi_dbm: i8,
    pub security: Option<&'static str>,
    #[expect(dead_code)]
    pub retry_attempts: u32,
    pub last_error: Option<String>,
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub tx_errors: u64,
    pub rx_ccmp_errors: u64,
    pub rx_replays: u64,
    #[expect(dead_code)]
    pub rx_duplicates: u64,
    #[expect(dead_code)]
    pub rx_replays_ooo: u64,
    #[expect(dead_code)]
    pub link_mode: &'static str,
    #[expect(dead_code)]
    pub channel_width_mhz: u16,
    #[expect(dead_code)]
    pub link_speed_mbps: u32,
}

impl WifiInterfaceInfo {
    pub fn as_live_status(&self) -> WifiLiveStatus<'_> {
        WifiLiveStatus {
            available: self.available,
            state: self.state,
            data_port_open: self.data_port_open,
            ssid: self.ssid.as_deref(),
            last_error: self.last_error.as_deref(),
        }
    }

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
            rx_duplicates: 0,
            rx_replays_ooo: 0,
            link_mode: "legacy",
            channel_width_mhz: 20,
            link_speed_mbps: 0,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct WifiUiSig {
    state: &'static str,
    data_port_open: bool,
    scan_count: usize,
    saved_count: usize,
    ssid_hash: u64,
    err_hash: u64,
}

struct WifiService {
    ctrl: WifiController<Ax200Hw>,
    store: WifiProfileStore,
    pending_autoconnect: bool,
    last_ui_sig: WifiUiSig,
    status_scratch: WifiStatusSnapshot,
}

const FW_DECODE_BUDGET_NS: u64 = 2_000_000;

struct KernelWifiInitOps {
    probe: Option<Ax200PciProbe>,
    loader: IncrementalFirmwareLoader,
    fw: Option<ParsedFirmware>,
    hw: Option<Ax200Hw>,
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

struct WifiInitState {
    scheduler: WifiInitScheduler,
    ops: KernelWifiInitOps,
}

static WIFI_STATE: SpinMutex<Option<WifiService>> = SpinMutex::new(None);
static WIFI_INIT: SpinMutex<Option<WifiInitState>> = SpinMutex::new(None);
static WIFI_INIT_ERROR: SpinMutex<Option<String>> = SpinMutex::new(None);
static WIFI_S3_STATE: SpinMutex<WifiS3State> = SpinMutex::new(WifiS3State::new());
static WIFI_S3_STORE: SpinMutex<Option<WifiProfileStore>> = SpinMutex::new(None);
static WIFI_AIRGAP_BLOCKED: AtomicBool = AtomicBool::new(false);
static WIFI_STOPPED: AtomicBool = AtomicBool::new(false);
static WIFI_DMA_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static WIFI_NET_REGISTERED: AtomicBool = AtomicBool::new(false);
static WIFI_S3_RESUME_ACTIVE: AtomicBool = AtomicBool::new(false);
static WIFI_S3_RESUME_PROGRESSED: AtomicBool = AtomicBool::new(false);
static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);
static WIFI_UI_REV: AtomicU64 = AtomicU64::new(1);
static WIFI_LINK_EPOCH: AtomicU64 = AtomicU64::new(1);

pub fn ui_revision() -> u64 {
    WIFI_UI_REV.load(Ordering::Acquire)
}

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

fn generate_snonce(sta_mac: [u8; 6]) -> Result<[u8; 32], String> {
    let mut seed = [0u8; 64];
    for chunk in seed[..32].as_chunks_mut::<8>().0 {
        let v = read_hw_rng64().ok_or_else(|| {
            String::from("hardware RNG (RDSEED/RDRAND) unavailable for WPA2 SNonce")
        })?;
        *chunk = v.to_le_bytes();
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
    fn ui_sig(&self) -> WifiUiSig {
        let mlme = self.ctrl.mlme();
        WifiUiSig {
            state: mlme.state().as_str(),
            data_port_open: self.ctrl.is_data_port_open(),
            scan_count: mlme.scan_results().len(),
            saved_count: self.store.profiles().len(),
            ssid_hash: fnv1a64_opt_nz(mlme.current_ssid()),
            err_hash: fnv1a64_opt_nz(self.ctrl.last_error_str()),
        }
    }

    fn note_ui_change(&mut self) {
        let sig = self.ui_sig();
        if sig != self.last_ui_sig {
            self.last_ui_sig = sig;
            WIFI_UI_REV.fetch_add(1, Ordering::Release);
        }
    }

    fn poll_once(&mut self, now_ns: u64) {
        let mac = self.ctrl.hw().mac();
        let scan_done_idle = self.ctrl.poll_once(now_ns, || generate_snonce(mac));
        if scan_done_idle && self.pending_autoconnect {
            self.pending_autoconnect = false;
            self.try_autoconnect_from_scan(now_ns);
        }
        self.note_ui_change();
    }

    fn try_autoconnect_from_scan(&mut self, now_ns: u64) {
        let Some(profile_ref) = self.store.best_match_for_ssids(
            self.ctrl
                .mlme()
                .scan_results()
                .iter()
                .map(|b| b.ssid.as_str()),
        ) else {
            return;
        };
        let snonce = match snonce_for_profile(profile_ref, self.ctrl.hw().mac()) {
            Ok(n) => n,
            Err(err) => {
                kprintln!("[wifi] Auto-connect aborted: {err}");
                return;
            }
        };
        let profile = profile_ref.clone();
        kprintln!(
            "[wifi] Auto-connecting saved profile: {}",
            RedactedWifiProfileDisplay {
                ssid: &profile.ssid,
                security: profile.credentials.kind_str(),
                auto_connect: profile.auto_connect,
                priority: profile.priority,
            }
        );
        WIFI_LINK_EPOCH.fetch_add(1, Ordering::Release);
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
        let speed = if open {
            svc.ctrl.hw().link_speed_mbps().max(54)
        } else {
            0
        };
        (open, speed, true)
    }

    fn link_epoch(&self) -> u64 {
        WIFI_LINK_EPOCH.load(Ordering::Acquire)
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

    fn irq_stats(&self) -> NicIrqStats {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return NicIrqStats::default();
        }
        let guard = WIFI_STATE.lock();
        guard
            .as_ref()
            .map_or_else(NicIrqStats::default, |svc| svc.ctrl.hw().irq_stats())
    }

    fn arm_rx_irq_for_idle(&mut self) -> ArmOutcome {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return ArmOutcome::NotCapable;
        }
        let Some(mut guard) = WIFI_STATE.try_lock() else {
            return ArmOutcome::RxAlreadyPending;
        };
        let Some(svc) = guard.as_mut() else {
            return ArmOutcome::NotCapable;
        };
        let sw_rx_pending = svc.ctrl.rx_queue_len() > 0;
        svc.ctrl.hw_mut().arm_rx_irq_for_idle(sw_rx_pending)
    }

    fn disarm_rx_irq_on_wake(&mut self, irq_fired: bool) -> bool {
        if WIFI_STOPPED.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = WIFI_STATE.lock();
        let Some(svc) = guard.as_mut() else {
            return false;
        };
        svc.ctrl.hw_mut().disarm_rx_irq_on_wake(irq_fired)
    }

    fn suspend_rx_irq(&mut self) {
        if let Some(mut guard) = WIFI_STATE.try_lock()
            && let Some(svc) = guard.as_mut()
        {
            svc.ctrl.hw_mut().suspend_rx_irq();
        }
    }

    fn shutdown_dma(&self) {
        // Delegates to the single idempotent, non-blocking shutdown path shared with cpu::reboot().
        shutdown_for_reboot();
    }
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

#[expect(dead_code)]
pub fn irq_stats() -> NicIrqStats {
    if WIFI_STOPPED.load(Ordering::Acquire) {
        return NicIrqStats::default();
    }
    let guard = WIFI_STATE.lock();
    guard
        .as_ref()
        .map_or_else(NicIrqStats::default, |svc| svc.ctrl.hw().irq_stats())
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

/// Quiesces Intel AX200 DMA, masks RX MSI interrupts, and preserves the active connection
/// profile and saved profile store so [`resume_after_s3`] can restore Wi-Fi non-blockingly.
pub fn suspend_for_s3() {
    let airgap = WIFI_AIRGAP_BLOCKED.load(Ordering::Acquire);
    let was_stopped = WIFI_STOPPED.swap(true, Ordering::AcqRel);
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
/// [`poll_tick`] without delaying desktop interactivity.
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
