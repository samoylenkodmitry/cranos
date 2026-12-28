//! Fail-closed STA wireless controller bridging [`WifiMlme`] with any [`WifiHardware`] device.
//!
//! Enforces:
//! - Aborting an [`MlmeAction`] batch immediately on any required hardware failure, tearing down
//!   keys/BSS, closing the data port, clearing stale RX frames, and retaining the error.
//! - Confirming `data_port_open` only after every prerequisite hardware step succeeds.
//! - Requiring link-layer protection on BOTH TX and RX for ordinary WPA2 data frames (never
//!   falling back to plaintext TX or accepting unprotected RX data when WPA2 is active).

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::wifi::frame::AssocLinkConfig;
use crate::wifi::mlme::{MlmeAction, MlmeState, WifiMlme, WifiStatusSnapshot};
use crate::wifi::profile::WifiProfile;

pub const MAX_RX_ETH_QUEUE: usize = 128;

#[derive(Clone, Debug)]
pub enum WifiRxEvent {
    BeaconOrProbe {
        frame: Vec<u8>,
        freq_mhz: u16,
        rssi_dbm: i8,
    },
    Mgmt {
        frame: Vec<u8>,
    },
    Eapol {
        src_mac: [u8; 6],
        payload: Vec<u8>,
        was_protected: bool,
    },
    EthData {
        frame: Vec<u8>,
        was_protected: bool,
    },
    ScanComplete,
    BeaconLoss,
    HwError(String),
}

pub trait WifiHardware {
    fn mac(&self) -> [u8; 6];
    fn start_scan(&mut self, channels: &[u8]) -> Result<(), String>;
    fn tune_and_prepare_bss(
        &mut self,
        bssid: [u8; 6],
        channel: u8,
        freq_mhz: u16,
        beacon_interval: u16,
    ) -> Result<(), String>;
    fn configure_associated(
        &mut self,
        bssid: [u8; 6],
        aid: u16,
        beacon_interval: u16,
        link: AssocLinkConfig,
    ) -> Result<(), String>;
    fn send_mgmt(&mut self, frame: &[u8]) -> Result<(), String>;
    fn send_eapol(
        &mut self,
        dst_mac: [u8; 6],
        payload: &[u8],
        protected: bool,
    ) -> Result<(), String>;
    fn send_eth_frame(&mut self, eth_frame: &[u8], protected: bool) -> bool;
    fn install_pairwise_key(&mut self, tk: [u8; 16]) -> Result<(), String>;
    fn install_group_key(&mut self, key_id: u8, gtk: [u8; 16], rsc: [u8; 6]) -> Result<(), String>;
    fn clear_keys(&mut self);
    fn teardown_bss(&mut self);
    fn has_active_bss(&self) -> bool;
    fn is_ptk_installed(&self) -> bool;
    fn is_gtk_installed(&self) -> bool;
    fn poll_events(&mut self, out: &mut Vec<WifiRxEvent>);
}

pub struct WifiController<H: WifiHardware> {
    hw: H,
    mlme: WifiMlme,
    rx_eth_queue: VecDeque<Vec<u8>>,
    rx_poll_scratch: Vec<WifiRxEvent>,
    last_hw_error: Option<String>,
    rx_unprotected_drops: u64,
}

impl<H: WifiHardware> WifiController<H> {
    pub fn new(hw: H) -> Self {
        let mac = hw.mac();
        Self {
            hw,
            mlme: WifiMlme::new(mac),
            rx_eth_queue: VecDeque::new(),
            rx_poll_scratch: Vec::with_capacity(16),
            last_hw_error: None,
            rx_unprotected_drops: 0,
        }
    }

    /// Ensures the internal hardware-RX poll scratch vector holds at least `cap` slots.
    pub fn reserve_poll_scratch(&mut self, cap: usize) {
        self.rx_poll_scratch
            .reserve(cap.saturating_sub(self.rx_poll_scratch.len()));
    }

    pub fn hw(&self) -> &H {
        &self.hw
    }

    pub fn hw_mut(&mut self) -> &mut H {
        &mut self.hw
    }

    pub fn mlme(&self) -> &WifiMlme {
        &self.mlme
    }

    /// Returns the currently targeted or connected [`WifiProfile`], if any.
    pub fn target_profile(&self) -> Option<&WifiProfile> {
        self.mlme.target_profile()
    }

    pub fn is_data_port_open(&self) -> bool {
        if !self.mlme.is_data_port_open() {
            return false;
        }
        if self.mlme.requires_encryption()
            && (!self.hw.is_ptk_installed() || !self.hw.is_gtk_installed())
        {
            return false;
        }
        true
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_hw_error
            .clone()
            .or_else(|| self.mlme.status().last_error)
    }

    pub fn last_error_str(&self) -> Option<&str> {
        self.last_hw_error
            .as_deref()
            .or_else(|| self.mlme.last_error_str())
    }

    pub fn status(&self) -> WifiStatusSnapshot {
        let mut snap = self.mlme.status();
        snap.data_port_open = self.is_data_port_open();
        if let Some(hw_err) = self.last_hw_error.clone() {
            snap.last_error = Some(hw_err);
        }
        snap
    }

    pub fn rx_unprotected_drops(&self) -> u64 {
        self.rx_unprotected_drops
    }

    pub fn clear_rx_queue(&mut self) {
        self.rx_eth_queue.clear();
    }

    /// Pops the next queued RX Ethernet frame into caller-owned `out` by swapping buffers cleanly.
    pub fn pop_rx_eth_into(&mut self, out: &mut Vec<u8>) -> bool {
        if !self.is_data_port_open() {
            self.rx_eth_queue.clear();
            return false;
        }
        let Some(mut frame) = self.rx_eth_queue.pop_front() else {
            return false;
        };
        core::mem::swap(out, &mut frame);
        true
    }

    pub fn pop_rx_eth(&mut self) -> Option<Vec<u8>> {
        if !self.is_data_port_open() {
            self.rx_eth_queue.clear();
            return None;
        }
        self.rx_eth_queue.pop_front()
    }

    pub fn rx_queue_len(&self) -> usize {
        self.rx_eth_queue.len()
    }

    pub fn start_scan(&mut self, now_ns: u64) {
        let actions = self.mlme.start_scan(now_ns);
        self.execute_actions(actions, now_ns);
    }

    pub fn connect(&mut self, profile: WifiProfile, snonce: [u8; 32], now_ns: u64) {
        self.rx_eth_queue.clear();
        self.last_hw_error = None;
        let actions = self.mlme.connect(profile, snonce, now_ns);
        self.execute_actions(actions, now_ns);
    }

    pub fn disconnect(&mut self, now_ns: u64) {
        self.rx_eth_queue.clear();
        self.last_hw_error = None;
        let actions = self.mlme.disconnect();
        self.execute_actions(actions, now_ns);
    }

    /// Transmits an ordinary Ethernet II data frame over the active Wi-Fi link.
    /// Enforces link-layer encryption for WPA2 connections (refuses plaintext fallback).
    pub fn send_eth_frame(&mut self, frame: &[u8]) -> bool {
        if !self.is_data_port_open() {
            return false;
        }
        let require_enc = self.mlme.requires_encryption();
        if require_enc && (!self.hw.is_ptk_installed() || !self.hw.is_gtk_installed()) {
            return false;
        }
        self.hw.send_eth_frame(frame, require_enc)
    }

    fn abort_on_hw_failure(&mut self, err: String, now_ns: u64) {
        self.rx_eth_queue.clear();
        self.hw.clear_keys();
        if self.hw.has_active_bss() {
            self.hw.teardown_bss();
        }
        self.mlme.on_hardware_failure(&err, now_ns);
        self.last_hw_error = Some(err);
    }

    pub fn execute_actions(&mut self, actions: Vec<MlmeAction>, now_ns: u64) {
        for action in actions {
            match action {
                MlmeAction::StartScan { channels } => {
                    if let Err(err) = self.hw.start_scan(&channels) {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::TuneChannel { channel, freq_mhz } => {
                    let Some((bssid, beacon_interval)) = self
                        .mlme
                        .active_bss()
                        .map(|bss| (bss.bssid, bss.beacon_interval))
                    else {
                        self.abort_on_hw_failure(
                            String::from("TuneChannel without active BSS"),
                            now_ns,
                        );
                        return;
                    };
                    if let Err(err) =
                        self.hw
                            .tune_and_prepare_bss(bssid, channel, freq_mhz, beacon_interval)
                    {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::ConfigureBss { bssid, aid, link } => {
                    let bi = self.mlme.active_bss().map_or(100, |b| b.beacon_interval);
                    if let Err(err) = self.hw.configure_associated(bssid, aid, bi, link) {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::SendMgmt(frame) => {
                    let res = self.hw.send_mgmt(&frame);
                    // A teardown Deauth after active_bss is cleared is best-effort; an active
                    // join Auth/AssocReq failure aborts the batch fail-closed.
                    if let Err(err) = res
                        && self.mlme.active_bss().is_some()
                    {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::SendEapol { dst_mac, payload } => {
                    let protected = self.hw.is_ptk_installed();
                    if let Err(err) = self.hw.send_eapol(dst_mac, &payload, protected) {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::InstallPairwiseKey { tk, .. } => {
                    if let Err(err) = self.hw.install_pairwise_key(tk) {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::InstallGroupKey {
                    key_id, gtk, rsc, ..
                } => {
                    if let Err(err) = self.hw.install_group_key(key_id, gtk, rsc) {
                        self.abort_on_hw_failure(err, now_ns);
                        return;
                    }
                }
                MlmeAction::ClearKeys => {
                    self.rx_eth_queue.clear();
                    self.hw.clear_keys();
                }
                MlmeAction::SetDataPortOpen(open) => {
                    if open {
                        if self.mlme.requires_encryption()
                            && (!self.hw.is_ptk_installed() || !self.hw.is_gtk_installed())
                        {
                            self.abort_on_hw_failure(
                                String::from(
                                    "refused to open WPA2 data port without installed PTK/GTK",
                                ),
                                now_ns,
                            );
                            return;
                        }
                        self.mlme.confirm_data_port_open();
                        self.last_hw_error = None;
                    } else {
                        self.rx_eth_queue.clear();
                    }
                }
            }
        }

        // Tear down firmware PHY/MAC/STA contexts only after any polite Deauth has been sent.
        if self.mlme.active_bss().is_none() && self.hw.has_active_bss() {
            self.hw.teardown_bss();
        }
    }

    /// Polls hardware RX events, advances MLME + backoff ticks, and returns `true` if a scan
    /// completed while idle (allowing the caller to run saved-profile auto-connect).
    pub fn poll_once<F>(&mut self, now_ns: u64, mut next_snonce: F) -> bool
    where
        F: FnMut() -> Result<[u8; 32], String>,
    {
        let mut scan_completed_idle = false;
        let mut events = core::mem::take(&mut self.rx_poll_scratch);
        events.clear();
        self.hw.poll_events(&mut events);
        for ev in events.drain(..) {
            match ev {
                WifiRxEvent::BeaconOrProbe {
                    frame,
                    freq_mhz,
                    rssi_dbm,
                } => {
                    self.mlme
                        .on_beacon_or_probe(&frame, freq_mhz, rssi_dbm, now_ns);
                }
                WifiRxEvent::Mgmt { frame } => {
                    let actions = self.mlme.on_mgmt_frame(&frame, now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions, now_ns);
                    }
                }
                WifiRxEvent::Eapol {
                    src_mac, payload, ..
                } => {
                    let actions = self.mlme.on_eapol_frame(src_mac, &payload, now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions, now_ns);
                    }
                }
                WifiRxEvent::EthData {
                    frame,
                    was_protected,
                } => {
                    if !self.is_data_port_open() {
                        continue;
                    }
                    if self.mlme.requires_encryption() && !was_protected {
                        self.rx_unprotected_drops = self.rx_unprotected_drops.saturating_add(1);
                        continue;
                    }
                    if self.rx_eth_queue.len() < MAX_RX_ETH_QUEUE {
                        self.rx_eth_queue.push_back(frame);
                    }
                }
                WifiRxEvent::ScanComplete => {
                    let actions = self.mlme.on_scan_complete(now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions, now_ns);
                    }
                    if self.mlme.state() == MlmeState::Idle {
                        scan_completed_idle = true;
                    }
                }
                WifiRxEvent::BeaconLoss => {
                    self.rx_eth_queue.clear();
                    let actions = self.mlme.on_beacon_loss(now_ns);
                    if !actions.is_empty() {
                        self.execute_actions(actions, now_ns);
                    }
                }
                WifiRxEvent::HwError(msg) => {
                    self.abort_on_hw_failure(msg, now_ns);
                }
            }
        }
        self.rx_poll_scratch = events;

        let snonce_opt = if self.mlme.backoff_retry_due(now_ns) {
            if self.mlme.requires_encryption() {
                match next_snonce() {
                    Ok(n) => {
                        self.last_hw_error = None;
                        Some(n)
                    }
                    Err(err) => {
                        self.last_hw_error = Some(err);
                        return scan_completed_idle;
                    }
                }
            } else {
                self.last_hw_error = None;
                Some([0u8; 32])
            }
        } else {
            None
        };
        let tick_actions = self.mlme.tick(now_ns, snonce_opt);
        if !tick_actions.is_empty() {
            self.execute_actions(tick_actions, now_ns);
        }
        scan_completed_idle
    }
}
