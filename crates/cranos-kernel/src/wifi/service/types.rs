use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    RedactedWifiProfileDisplay, fnv1a64_opt_nz,
};
use cranos_runtime::wifi::controller::WifiController;
use cranos_runtime::wifi::mlme::WifiStatusSnapshot;
use cranos_runtime::wifi::notice::WifiLiveStatus;
use cranos_runtime::wifi::profile::WifiProfileStore;
use cranos_runtime::wifi::s3::WifiS3State;

use crate::kprintln;
use crate::sync::SpinMutex;
use crate::wifi::ax200::Ax200Hw;

use super::init::WifiInitState;
use super::rng::{generate_snonce, snonce_for_profile};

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

    pub(super) fn unavailable(airgap_blocked: bool, err: Option<String>) -> Self {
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
pub(super) struct WifiUiSig {
    pub(super) state: &'static str,
    pub(super) data_port_open: bool,
    pub(super) scan_count: usize,
    pub(super) saved_count: usize,
    pub(super) ssid_hash: u64,
    pub(super) err_hash: u64,
}

pub(super) struct WifiService {
    pub(super) ctrl: WifiController<Ax200Hw>,
    pub(super) store: WifiProfileStore,
    pub(super) pending_autoconnect: bool,
    pub(super) last_ui_sig: WifiUiSig,
    pub(super) status_scratch: WifiStatusSnapshot,
}

pub(super) static WIFI_STATE: SpinMutex<Option<WifiService>> = SpinMutex::new(None);
pub(super) static WIFI_INIT: SpinMutex<Option<WifiInitState>> = SpinMutex::new(None);
pub(super) static WIFI_INIT_ERROR: SpinMutex<Option<String>> = SpinMutex::new(None);
pub(super) static WIFI_S3_STATE: SpinMutex<WifiS3State> = SpinMutex::new(WifiS3State::new());
pub(super) static WIFI_S3_STORE: SpinMutex<Option<WifiProfileStore>> = SpinMutex::new(None);
pub(super) static WIFI_AIRGAP_BLOCKED: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_STOPPED: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_DATA_PORT_OPEN: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_DMA_SHUTDOWN: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_NET_REGISTERED: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_S3_RESUME_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_S3_RESUME_PROGRESSED: AtomicBool = AtomicBool::new(false);
pub(super) static WIFI_UI_REV: AtomicU64 = AtomicU64::new(1);
pub(super) static WIFI_LINK_EPOCH: AtomicU64 = AtomicU64::new(1);

pub fn ui_revision() -> u64 {
    WIFI_UI_REV.load(Ordering::Acquire)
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

    pub(super) fn note_ui_change(&mut self) {
        let sig = self.ui_sig();
        WIFI_DATA_PORT_OPEN.store(sig.data_port_open, Ordering::Release);
        if sig != self.last_ui_sig {
            self.last_ui_sig = sig;
            WIFI_UI_REV.fetch_add(1, Ordering::Release);
        }
    }

    pub(super) fn poll_once(&mut self, now_ns: u64) {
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
